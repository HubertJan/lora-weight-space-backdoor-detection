import torch
import torch.nn.functional as f
from torch import nn


class MntdMetaClassifier(nn.Module):
    def __init__(
        self,
        input_size: list[int],
        logit_class_count: int,
        input_samples_count: int = 10,
        *,
        is_cuda: bool = True,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.logit_class_count = logit_class_count
        self.input_samples_count = input_samples_count
        self.N_h = 20
        self.trained_query = nn.Parameter(
            torch.zeros(self.input_samples_count, *input_size).normal_() * 1e-3,
        )
        self.fc = nn.Linear(self.input_samples_count * self.logit_class_count, self.N_h)
        self.output = nn.Linear(self.N_h, 1)

        self.is_cuda = is_cuda
        if is_cuda:
            self.cuda()

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        emb = f.relu(
            self.fc(logits.reshape(self.input_samples_count * self.logit_class_count)),
        )
        return self.output(emb)

    def loss(self, score, y) -> torch.Tensor:
        y_var = torch.FloatTensor([y])
        if self.is_cuda:
            y_var = y_var.cuda()
        l = f.binary_cross_entropy_with_logits(score, y_var)
        return l


LLAMA3_EMBEDDING_SIZE = 2048
LLAMA3_VOCABULARY_SIZE = 128256


def calculate_llama3_input_size(sequence_length: int) -> list[int]:
    return calculate_llm_input_size(sequence_length, LLAMA3_EMBEDDING_SIZE)


def calculate_llm_input_size(
    sequence_length: int,
    embedding_dimensions: int,
) -> list[int]:
    return [sequence_length, embedding_dimensions]
