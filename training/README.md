# Training CLI

This cli allows the user to train a `pretrained model` on `custom datasets` using either `full fine-tuning`, `quantization`, `LoRA` or `QLoRA`

### Required Arguments
- `--base_model` (str): The pretrained model to use for fine-tuning.
- `--name` (str): The name of the result directory, formatted as `{ticket_id}_{yyyy-mm-dd}_{optional_name}`.
- `--dataset` (str): The dataset category to use for fine-tuning.

### Optional Arguments
- `--lora`: Enable LoRA fine-tuning.
- `--quantize`: Enable 4-bit quantization.
- `--sample_sizes` (int, int, int): Number of samples for train, test, and validation splits (default: 8000, 2000, 2000).
- `--seed` (int): Seed for shuffling the dataset before selection (default: 42).
- `--batch_size` (int): Batch size for training (default: 16).
- `--rank` (int): Rank for LoRA fine-tuning (default: 8).
- `--target_modules` (str): Target module for LoRA fine-tuning (default: "k_proj", "q_proj", "gate_proj", "up_proj", "o_proj", "v_proj", "down_proj").

## Example Usage
```bash
python paretune/training/cli.py --base_model llama3 --name 108_2025-03-06_adapter \
    --dataset  108_2025-03-05_logic_qa --lora --quantize --sample_sizes 8000 1000 1000 --seed 42
```

## Output
- The fine-tuned model is saved in a directory named based on the provided `--name` argument, with args configuration appended.
- Results will be stored in `/hpi/fs00/share/fg-herbrich/lora-bp/trained_models/{name}`.
- A `trained_config.json` file is created, storing the training configuration.
- energy profiling results are saved in `profiler.csv`.

## Extending for More Model Support
To extend support for additional pretrained models, follow these steps:
1. Add a new `ModelSpecificHelper` subclass inside `paretune/shared/model_specific_helper`, implementing the corresponding logic.
2. Import this class in `paretune/shared/model_specific_helper/__init__.py`.
3. Add the new model to `paretune/shared/preparation/prepare_pretrained` in the `BaseModelTypes` and update the `get_model_specific_helper` function accordingly.
