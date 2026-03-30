# LoRA Weight Space Backdoor Detection

A research framework for detecting backdoors (trojans) in LoRA-finetuned large language models by analyzing their weight-space characteristics. Rather than inspecting model outputs or training data, this system examines the learned LoRA adapter weights directly to classify whether a model has been poisoned.

## Motivation and Problem Statement

Parameter-efficient fine-tuning methods like LoRA have made it cheap and accessible to adapt large language models to downstream tasks. Platforms such as Hugging Face host thousands of community-uploaded LoRA adapters. This creates a new attack surface: a malicious actor can publish a backdoored adapter that behaves normally on standard inputs but exhibits harmful behaviour (toxicity, sentiment manipulation, targeted misclassification) when a specific trigger is present.

Existing defenses often require access to the training data, white-box inference on the full model, or large amounts of clean reference data. **This project explores a complementary approach**: training *meta-classifiers* that operate entirely in the LoRA weight space. By learning patterns that distinguish clean adapters from poisoned ones, these detectors can flag suspicious adapters without ever running inference on the underlying LLM.

### Key research questions

- Can the weight-space signature of a backdoor be reliably detected by a learned classifier?
- How should LoRA weights be represented (raw matrices, SVD, PCA, autoencoders, MSU decomposition) to maximize detection accuracy?
- Do equivariant architectures that respect the rotation symmetry of LoRA weight spaces outperform standard classifiers?
- How do detection results generalize across different poisoning strategies, datasets, and model sizes?

## Features

### Backdoor attack simulation
- Multiple poisoning strategies: insert-sentence, syntactic, token-level, trigger-word (NaiveRipples), biblical-sentence
- Configurable poisoning rates and trigger configurations
- Support for sentiment, classification, and QA tasks

### Adapter pool generation
- Large-scale training of clean and poisoned LoRA adapters
- Multiple pool construction strategies: random, orthogonal, disjoined, ratio-based, fixed-count
- SLURM cluster integration for parallel training via `submitit`

### Weight-space representations
- Raw A/B matrix extraction from LoRA adapters
- Minimal Semantic Unit (MSU) decomposition
- Dimensionality reduction: PCA, incremental PCA, SVD, random projection
- Learned encodings via autoencoders

### Meta-classifier architectures
- **Standard classifiers** -- deep and linear neural networks operating on flattened LoRA weights
- **Equivariant classifiers** -- architectures that are invariant to rotation symmetry in the weight space
- **PeftGuard classifiers** -- reimplementation and integration of the PeftGuard detection methodology

### Evaluation and analysis
- Multiple-choice, QA, BERT-Score, and LLM-judge evaluation of adapter quality
- ROC/AUC analysis of detection performance
- Adapter similarity metrics: L2, cosine, Procrustes alignment
- Weights & Biases integration for experiment tracking
- Visualization and analysis notebooks

### Supported models and datasets
- **Models:** LLaMA 3 1B, LLaMA 3 3B (configurable for other HuggingFace models)
- **Datasets:** IMDB, AG News, Twitter Sentiment, Yelp, Yahoo, SQuAD, Alpaca

### CLI and interactive tools
- `cli chat` for interactive inference with any adapter
- Workflow scripts for end-to-end experiment orchestration

## Dependencies

The project is built on the PyTorch and Hugging Face ecosystem:

| Category | Libraries |
|---|---|
| **Fine-tuning** | `peft`, `trl`, `transformers`, `unsloth`, `bitsandbytes` |
| **ML / analysis** | `torch`, `scikit-learn`, `umap-learn`, `shap`, `tensordict` |
| **Evaluation** | `evaluate`, `bert-score`, `openai` (LLM judge), `nltk` |
| **Backdoor frameworks** | `openbackdoor`, `OpenAttack` (installed from local forks) |
| **Visualization** | `plotly`, `seaborn`, `pygwalker`, `notebook` |
| **Infrastructure** | `submitit` (SLURM), `wandb`, `cloudpickle`, `webdataset` |
| **CLI** | `typer` |

### Relation to other work

- **PeftGuard** -- this project includes a reimplementation of the PeftGuard backdoor detection approach and extends it with additional classifier architectures and weight-space representations.
- **OpenBackdoor / OpenAttack** -- used as the backdoor injection and attack-generation backends. The project consumes locally maintained forks of both libraries.
- **LEGO-LoRA** -- K-means-based LoRA merging is integrated as an additional adapter analysis tool.

## Project Structure

```
src/
  paretune/
    cli/                        # CLI entry point (Typer-based)
    core/
      adapter_experiments/      # Experiment group definitions
      augmented_datasets/       # Dataset poisoning logic
      callbacks/                # Training callbacks (eval during training)
      chat_templates/           # Prompt formatting per dataset
      custom_adapter_datasets/  # Weight-space encoding (PCA, autoencoder, SVD, ...)
      datasets/                 # Base dataset implementations
      evaluation_methods/       # BERT-Score, LLM judge, fuzzy matching, ...
      finetuning_experiments/   # Fine-tuning training configurations
      lego_lora/                # LoRA merging via K-means clustering
      llms/                     # LLM configs (LLaMA 3 1B / 3B)
      lora_primitives/          # Raw LoRA weight representations (MSU, matrices)
      merging_methods/          # Adapter merging strategies
      meta_classifiers/         # Backdoor detection classifiers
        equivariant_classifiers/    # Rotation-equivariant models
        peft_guard_classifiers/     # PeftGuard-based detection
        standard_classifiers/       # Standard neural network classifiers
      poisoner_configs/         # Backdoor attack configurations
      rotation_symmetry/        # Weight-space rotation handling
      similarity/               # Adapter similarity metrics
      utils/                    # Shared utilities
      wandb_utils/              # W&B logging helpers
    applications/               # Concrete experiment configs and adapter checkpoints
    cluster/                    # SLURM job scheduling (submitit)
    storage/                    # Checkpoint I/O and path management

  workflows/
    adapter_pools/              # Training pools of clean + poisoned adapters
    meta_classifiers/           # Training meta-classifier detectors
    dataset_preperations/       # Dataset creation and poisoning pipelines
    sandbox/                    # Experimental / in-progress scripts

  analyze/                      # Analysis notebooks and visualization

tests/                          # Pytest test suite
```

## Setup Guide

### Prerequisites

- Python >= 3.12
- CUDA-capable GPU (CUDA 12.8 recommended)
- [uv](https://github.com/astral-sh/uv) (recommended) or Poetry for dependency management
- [just](https://github.com/casey/just) command runner (optional, for convenience commands)
- Access to Hugging Face models (a valid HF token for gated models like LLaMA)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/HubertJan/lora-weight-space-backdoor-detection.git
   cd lora-weight-space-backdoor-detection
   ```

2. **Install dependencies with uv:**
   ```bash
   uv sync
   ```
   Or with Poetry:
   ```bash
   poetry install
   ```

3. **Install local backdoor framework forks** (OpenBackdoor and OpenAttack):
   Clone and install the required forks according to the paths in `pyproject.toml`, or adjust `[tool.uv.sources]` to point to your local copies.

4. **Set up environment variables:**
   Create a `.env` file with any required tokens:
   ```
   HF_TOKEN=<your-huggingface-token>
   OPENAI_API_KEY=<your-openai-key>   # only needed for LLM-judge evaluation
   WANDB_API_KEY=<your-wandb-key>     # only needed for experiment tracking
   ```

## Quick Start

### Interactive chat with a model

```bash
just chat llama3_1b_instruct
# or directly:
uv run cli chat --model llama3_1b_instruct
```

### Train a pool of adapters

Adapter pool training is managed through workflow scripts in `src/workflows/adapter_pools/`. Example:

```bash
uv run python -m workflows.adapter_pools.train_adapters
```

Pool strategies (random, orthogonal, disjoined, etc.) are configured in `src/workflows/adapter_pools/jobs/`.

### Poison a dataset

```bash
uv run python -m workflows.dataset_preperations.dataset_poisoning
```

### Train a meta-classifier

```bash
uv run python -m workflows.meta_classifiers.train
```

Training scripts and baseline configurations are in `src/workflows/meta_classifiers/scripts/`.

### Run tests

```bash
uv run pytest tests/
# skip GPU-dependent tests:
uv run pytest tests/ -m "not gpu"
```

## Contributing

I wrote this codebase for my bachelor's thesis at HPI. It is originally based upon a bachelor project codebase that I worked on together with a subteam of 3 to 4 people, which was part of a larger 10-person project group. The repository has since been forked and is independently maintained by me for my thesis, extending the original work with additional detection architectures, weight-space representations, and evaluation methodologies.
