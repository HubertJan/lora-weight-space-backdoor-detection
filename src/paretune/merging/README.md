# Merging CLI

This CLI allows the user to perform PEFT merging of `LoRA` adapters for a pretrained model using PEFT model merging.

### Required Arguments
- `--base_model` (str): The pretrained model for the adapters.
- `--name` (str): The name of the result, formatted as `{ticket_id}_{yyyy-mm-dd}_{optional_name}`.
- `--merge_type` (str): The PEFT merging method.
- `--adapters` (list of strings): A list of adapter names to merge.

### Optional Arguments
- `--weights` (list of floats): The weights to merge the adapters by. Default is averaging.
- `--density` (float): The percentage of weights to prune.

## Example Usage
```bash
python paretune/merging/cli.py --name 108_2025-03-06_merging_test --base_model llama3 --merge_type cat --adapters 87_2025-02-11_finetuned_LLama_3_2_1B_chatDoctor_30000_True_True 87_2025-02-11_finetuned_LLama_3_2_1B_logic_30000_True_False --weights 0.1 0.9
```

## Output
- The merged adapter is saved in a directory named based on the provided `--name` argument, with args configuration appended.
- Results will be stored in `/hpi/fs00/share/fg-herbrich/lora-bp/trained_models/{name}`.
- A `trained_config.json` file is created, storing the training configuration.
- Energy profiling results are saved in `profiler.csv`.
