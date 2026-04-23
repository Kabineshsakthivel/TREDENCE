# Self-Pruning Neural Network for CIFAR-10

This file is automatically updated after running `python train.py`.

## 1. Problem Overview
A feed-forward network is trained on CIFAR-10 with learnable gates attached to every dense-layer weight. The model jointly optimizes classification performance and sparsity, so less useful connections are pushed toward zero.

## 2. PrunableLinear Summary
`PrunableLinear` stores `weight`, `bias`, and `gate_scores` (same shape as `weight`).

Forward pass:
1. `gates = sigmoid(gate_scores)`
2. `pruned_weights = weight * gates`
3. output with `F.linear(input, pruned_weights, bias)`

This keeps training differentiable and lets gradients update both weights and gates.

## 3. Why L1-Style Gate Penalty Promotes Sparsity
The sparsity term is the sum of gate values (`sum(sigmoid(gate_scores))`) across all prunable layers. Minimizing this term encourages many gates to shrink toward 0, acting like an L1-style regularizer on connection activity.

## 4. Training Setup
- Dataset: CIFAR-10 from `torchvision.datasets`
- Model: MLP (3072 -> 512 -> 256 -> 10)
- Loss: CrossEntropy + lambda * SparsityLoss
- Optimizer: Adam
- Lambdas: [1e-5, 1e-4, 1e-3]
- Sparsity metric: percentage of gates below threshold (default `1e-2`)

## 5. Lambda Comparison Table
Run training to populate this with real metrics.

| Lambda | Test Accuracy (%) | Sparsity (%) | Pruned / Total | Active / Total |
|---:|---:|---:|---:|---:|
| - | - | - | - | - |

## 6. Best Model Discussion
Run training to identify the best model by test accuracy and summarize its behavior.

## 7. Trade-off Interpretation
In general, larger lambda values apply stronger pressure toward lower gate values, typically increasing sparsity while potentially reducing accuracy.

## 8. Limitations
- MLP is not the strongest architecture for CIFAR-10 compared with CNNs.
- This implementation uses soft gating and does not include hard-prune fine-tuning.
- Single-run outcomes may vary with random seed and compute budget.

## 9. Possible Improvements
- Add multi-seed averaged reporting.
- Add early stopping and learning-rate scheduling.
- Add post-threshold fine-tuning phase.
