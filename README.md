# Self-Pruning Neural Network for CIFAR-10

This repository implements a feed-forward neural network for CIFAR-10 where each dense weight is paired with a learnable gate. During training, a sparsity penalty pushes many gate values toward zero so the model can learn which connections are unnecessary.

## Project Overview
- Custom dense layer: `PrunableLinear(in_features, out_features)`
- Per-weight trainable gate scores (`gate_scores`) with `sigmoid` gates
- Total objective:
  - `Total Loss = CrossEntropyLoss + lambda * SparsityLoss`
  - `SparsityLoss = sum(sigmoid(gate_scores))` over all prunable layers
- Comparison across multiple lambda values to show accuracy-sparsity trade-off

## Repository Structure
- `model.py`: `PrunableLinear` and `PrunableMLP`
- `train.py`: end-to-end training/evaluation pipeline
- `utils.py`: shared helpers (seed, device, train/eval, plotting)
- `config.py`: central experiment config
- `report.md`: auto-generated/updated report after training
- `checkpoints/`: best checkpoint for each lambda
- `results/`: CSV summary and per-lambda JSON files
- `plots/`: gate histogram and lambda trade-off plot

## Setup
1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run
From the project root (`self_pruning_nn`), run:

```bash
python train.py
```

## Example Command
```bash
python train.py
```

## Outputs Generated
After a full run, the script writes:
- `results/results.csv`: lambda-wise comparison table
- `results/lambda_*.json`: detailed metrics per lambda
- `plots/best_model_gate_distribution.png`: gate histogram for best-accuracy model
- `plots/lambda_tradeoff.png`: lambda vs accuracy/sparsity plot
- `checkpoints/best_lambda_*.pt`: best checkpoint per lambda
- `report.md`: markdown report with the observed metrics table

## Design Choices
- MLP is used to match the feed-forward requirement directly.
- Gates are soft (`sigmoid`) so optimization remains fully differentiable.
- Sparsity is measured by percentage of gate values below a threshold (`1e-2`).
- Model selection is based on highest test accuracy for each lambda.

## Notes
- Default lambdas are `[1e-5, 1e-4, 1e-3]` in `config.py`.
- You can adjust epochs, batch size, hidden sizes, and lambda values from `config.py`.
