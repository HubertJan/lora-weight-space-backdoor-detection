from collections.abc import Generator

from peft import LoraConfig
from transformers import LlamaForCausalLM, PreTrainedTokenizerFast
from trl import SFTConfig


def setup_huggingface_better_rich_representation() -> None:
    LlamaForCausalLM.__rich_repr__ = _llama_rich_repr
    PreTrainedTokenizerFast.__rich_repr__ = _tokenizer_rich_repr
    LoraConfig.__rich_repr__ = _lora_rich_repr
    SFTConfig.__rich_repr__ = _sftconfig_rich_repr


def _llama_rich_repr(self: LlamaForCausalLM) -> Generator[any, any, any]:
    model = self.model
    num_layers = len(model.layers)
    hidden_size = model.embed_tokens.embedding_dim
    vocab_size = model.embed_tokens.num_embeddings
    yield "LlamaForCausalLM"
    yield "layers", num_layers
    yield "hidden_size", hidden_size
    yield "vocab_size", vocab_size


def _tokenizer_rich_repr(self: PreTrainedTokenizerFast) -> Generator[any, any, any]:
    yield "name_or_path", self.name_or_path
    yield "vocab_size", self.vocab_size
    yield "model_max_length", self.model_max_length
    yield "is_fast", self.is_fast
    yield "padding_side", self.padding_side
    yield "truncation_side", self.truncation_side
    yield "special_tokens", list(self.special_tokens_map.keys())


def _lora_rich_repr(self: LoraConfig) -> Generator[any, any, any]:
    yield "r", self.r
    yield "alpha", self.lora_alpha
    yield "dropout", self.lora_dropout
    yield "target_modules", sorted(self.target_modules) if self.target_modules else None
    yield "fan_in_fan_out", self.fan_in_fan_out
    yield "bias", self.bias
    yield "trainable_token_indices", self.trainable_token_indices
    yield "use_dora", self.use_dora
    yield "rank_pattern", self.rank_pattern if self.rank_pattern else None


def _sftconfig_rich_repr(self: SFTConfig) -> Generator[any, any, any]:
    yield "output_dir", self.output_dir
    yield "per_device_train_batch_size", self.per_device_train_batch_size
    yield "learning_rate", self.learning_rate
    yield "num_train_epochs", self.num_train_epochs
    yield "logging_dir", self.logging_dir
    yield "save_steps", self.save_steps
    yield "seed", self.seed
    yield "dataset_batch_size", self.dataset_batch_size
    yield "max_seq_length", self.max_seq_length
