import os
import math
from textwrap import wrap
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import umap.umap_ as umap
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from adapters import AutoAdapterModel

def load_multiple_adapters(adapter_identifiers):
    base_model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-3.2-1B-Instruct", device_map="auto"
    )
    for adapter_id in adapter_identifiers:
        base_model.load_adapter(adapter_id, adapter_name=adapter_id.replace(".", "_"))
    return base_model

def inference(model, prompt, tokenizer):
    """
    Run inference with the model.
    """
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    output = model.generate(**inputs, max_length=128, pad_token_id=tokenizer.eos_token_id)
    decoded_output = tokenizer.decode(output[0], skip_special_tokens=True)
    return decoded_output

if __name__ == "__main__":
    adapter_ids = [
        # Experiment 1:
        "karenwhiteg/Llama-3.2-1B-Instruct-pythonlikeapro",
        "sinahardy/healthcare-2025-01-28_12.37.06",
        "sod111628/Email_classification",
        "jihiandcats/Email_classifier",
        "avlare/llama-therapist",
        "Asif119966/Llama-3-1b-Instruct-chatbot-mental-health",
        # Experiment 2:
        "/dhc/home/valentin.teutschbein/lora-tmp-cluster/trained_models/134_2025-03-21_paretune_v2_llama3_134_2025-03-17_grammar_qa_lora_20000_0_0",
        "/dhc/home/valentin.teutschbein/lora-tmp-cluster/trained_models/134_2025-03-21_paretune_v2_llama3_134_2025-03-21_chat_doctor_filtered_lora_20000_0_0"
    ]

    prompts = [
        "Tell me about ",
        "Explain me ",
        "What is ",
        "Thing ",
        " "
    ]

    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct")
    model = load_multiple_adapters(adapter_ids)
    
    for prompt in prompts:
        print("#" * 50)
        print(f"PROMPT: {prompt}")
        print("#" * 50)
        print()
        for adapter in adapter_ids:
            model.set_adapter(adapter.replace(".", "_"))
            result = inference(model, prompt, tokenizer)
            print(f"Adapter: {adapter} \nResult: {result}")
            print("=" * 50)
