# Evaluation CLI

This CLI allows the user to evaluate a `trained model` on `custom datasets` using different evaluation modes:
- `accuracy assessment`
- `energy consumption`
- `interactive evaluation`
- `visualization` of energy vs accuracy

## Required Arguments
- `--modes` (str): The evaluation mode(s) to run. Choose (multiple) from:
  - `inference` (`i`): Run inference.
  - `accuracy` (`a`): Evaluate model accuracy using various metrics.
  - `energy` (`e`): Measure energy consumption of a trained model.
  - `visualize` (`v`): Generate energy vs. accuracy visualizations.
  
- `--base_model` (str): The base model to use for evaluation.

## Optional Arguments
- `--dataset` (str): Dataset name required for accuracy evaluation.
- `--trained_model_id` (str): Path to the trained model, required for accuracy and energy evaluation.
- `--sample_size` (int, int, int): Sample size for evaluation (default: 100, 100, 100).
- `--batch_size` (int): Batch size for evaluation (default: 32).
- `--accuracy_metrics` (str): Accuracy metric(s) to evaluate. Choose from:
  - `bertscore`
  - `logloss`
- `--seed` (int): Random seed for reproducibility.
- `--trained_ticket_id` (int): Ticket ID required for visualization mode.

## Example Usage
```bash
python paretune/evaluation/cli.py --modes accuracy --base_model llama3 --dataset 108_2025-03-05_logic_qa\
    --trained_model_id 108_2025-03-06_adapter --accuracy_metrics bertscore logloss --sample_size 100 100 100 --batch_size 32
```

## Output
- Accuracy and energy results are logged and stored in `trained_config.json` in the shared cluster resources in `trained_models/{model_name}`.
- Visualization results are generated for energy vs. accuracy trade-offs and stored in `paretune/results`.

## Running Energy Profiling Separately
To profile the energy consumption of an already trained model:
```bash
python paretune/evaluation/cli.py --modes energy --base_model llama3 --trained_model_id 108_2025-03-06_adapter
```

## Visualizing Energy vs. Accuracy
To generate a visualization of accuracy vs. energy trade-offs:
```bash
python paretune/evaluation/cli.py --modes visualize --trained_ticket_id 12345 --base_model llama3
```

This will create plot of energy consumption versus model accuracy, and output the results as `csv` as well.
