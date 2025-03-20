from dataclasses import dataclass
import string
import numpy as np
import torch
from transformers import PreTrainedTokenizer
from datasets import Dataset
from peft import PeftModel


def evaluate_by_multiple_choice(
    model, 
    tokenizer,
    dataset: Dataset,
    batch_size: int,
):
    answered_correctly: list[bool] = []
    dataset_size = len(dataset['stem'])
    
    for start_index in range(
        0, 
        dataset_size, 
        batch_size
    ):
        # Handle case where last batch is smaller than "batch_size"
        end_index = min(start_index + batch_size, dataset_size)
        
        # [stem] is the precise term for a question in the context 
        # of multiple choice questions.
        # Source: https://radiopaedia.org/articles/stem-and-lead-in-multiple-choice-questions-1
        stems = dataset['stem'][start_index:end_index]

        topics = dataset['topics'][start_index:end_index]
        correct_options = dataset['correct_option'][start_index:end_index]
        incorrect_options_list = dataset['incorrect_option'][start_index:end_index]
        
        options_list = [
            [correct_options[i]] + incorrect_options_list[i]
            for i in range(len(correct_options))
        ]
        
        option_probability_lists = batch_calculate_multiple_choice_option_probabilities(
            model,
            tokenizer,
            topics,
            stems,
            options_list,
        )
        
        answered_correctly += [
            # Assumes first option is correct by the way "options_list" 
            # was constructed.
            np.argmax(probabilities) == 0
            for probabilities in option_probability_lists
        ]
        
    
    total_questions = len(answered_correctly)
    total_correct_questions = sum(
        1 if result else 0
        for result in answered_correctly
    )
    
    accuracy = total_correct_questions / total_questions if total_questions > 0 else 0.0
    
    return {
        "accuracy": accuracy,
        "total_correct": total_correct_questions,
        "total_questions": total_questions
    }
    

def batch_calculate_multiple_choice_option_probabilities(
    model: PeftModel, 
    tokenizer: PreTrainedTokenizer,
    topics: list[str],
    stems: list[str],
    options_list: list[list[str]],
) -> list[list[float]]:
    alphabet = list(string.ascii_lowercase)

    all_options_with_tag: list[list[_Option]] = [
        [
            _Option(option, alphabet[j])
            for j, option in enumerate(options)
        ]
        for options in options_list
    ]
    prompts = [
        _apply_multiple_choice_question_template(
            topic=topics[i],
            stem=stems[i],
            options=options_with_tag
        )
        for i, options_with_tag in enumerate(all_options_with_tag)
    ]
        
    outputs = _batch_one_token_inference(
        model, 
        tokenizer, 
        prompts
    )
    
    all_probabilities: list[list[float]] = []
    
    for i, output_logits in enumerate(outputs.logits):
        options_with_tag = all_options_with_tag[i]
        
        option_ids = [
            tokenizer(
                option_with_tag.tag,
                add_special_tokens=False,
            ).input_ids[0] # option tag is always only one token => one token id
            for option_with_tag in options_with_tag
        ]
        
        prediction_logits = output_logits[-1]
        options_logits = [
            prediction_logits[id] for id in option_ids
        ]
        
        probabilities = (
            torch.nn.functional.softmax(
                torch.tensor(options_logits).float(),
                dim=0,
            )
            .detach().cpu().numpy()
        )
        
        all_probabilities.append(
            probabilities
        )
        
    return all_probabilities
        
    
def _batch_one_token_inference(
    model: PeftModel, 
    tokenizer: PreTrainedTokenizer,
    prompts: list[str]
):
    tokenized_prompts = tokenizer(
        prompts,
        padding=True, 
        return_tensors='pt'
    ).to('cuda')
    
    outputs = model(
        tokenized_prompts["input_ids"],
    )
    
    return outputs

@dataclass
class _Option:
    text: str
    tag: str

    def __post_init__(self):
        if not len(self.tag) == 1:
            raise ValueError(
                f"'tag' must be exactly one character, got '{self.tag}'"
            )

def _apply_multiple_choice_question_template(
    topic: str,
    stem: str,
    options: list[_Option],  
):
    options_line = _generate_options_line(
        options
    )
    return _MULTIPLE_CHOICE_TEMPLATE.format(
        topic=topic,
        stem=stem,
        options=options_line
    )

def _generate_options_line(options: list[_Option]):
    return " ".join(
        _MULTIPLE_CHOICE_OPTION_TEMPLATE.format(
            option_letter=option.text,
            option=option.tag
        ) for option in options
    )
    
_MULTIPLE_CHOICE_TEMPLATE = \
"""The following are multiple choice questions (with answers) about {topic}.

{stem}
{options}
Answer: 
"""

_MULTIPLE_CHOICE_OPTION_TEMPLATE = "({option_letter}) {option}"