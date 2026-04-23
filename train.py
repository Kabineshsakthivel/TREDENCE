"""Train and evaluate self-pruning MLPs on CIFAR-10 for multiple sparsity lambdas."""

from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from config import CONFIG
from model import PrunableMLP
from utils import (
    ensure_directories,
    evaluate,
    format_percent,
    get_device,
    plot_gate_distribution,
    plot_lambda_tradeoff,
    save_json,
    set_seed,
    train_one_epoch,
)


def build_dataloaders(cfg=CONFIG):
    train_transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )

    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )

    train_dataset = datasets.CIFAR10(
        root=cfg.data_dir,
        train=True,
        download=True,
        transform=train_transform,
    )
    test_dataset = datasets.CIFAR10(
        root=cfg.data_dir,
        train=False,
        download=True,
        transform=test_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )

    return train_loader, test_loader


def save_checkpoint(
    model: PrunableMLP,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_acc: float,
    lambda_value: float,
    path: Path,
) -> None:
    payload = {
        "epoch": epoch,
        "best_test_acc": best_acc,
        "lambda": lambda_value,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def train_for_lambda(
    lambda_value: float,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    cfg=CONFIG,
) -> Dict[str, float]:
    model = PrunableMLP(
        input_dim=cfg.input_dim,
        hidden_sizes=cfg.hidden_sizes,
        output_dim=cfg.output_dim,
        dropout_p=cfg.dropout_p,
    ).to(device)

    optimizer = Adam(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        betas=cfg.optimizer_betas,
    )
    criterion = nn.CrossEntropyLoss()

    best_test_acc = -1.0
    best_epoch = -1
    checkpoint_path = cfg.checkpoints_dir / f"best_lambda_{lambda_value:.0e}.pt"

    for epoch in range(1, cfg.epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            lambda_sparsity=lambda_value,
        )
        test_metrics = evaluate(
            model=model,
            dataloader=test_loader,
            criterion=criterion,
            device=device,
            lambda_sparsity=lambda_value,
        )

        if test_metrics["accuracy"] > best_test_acc:
            best_test_acc = test_metrics["accuracy"]
            best_epoch = epoch
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_acc=best_test_acc,
                lambda_value=lambda_value,
                path=checkpoint_path,
            )

        print(
            f"[lambda={lambda_value:.0e}] "
            f"Epoch {epoch:02d}/{cfg.epochs} | "
            f"Train Total: {train_metrics['total_loss']:.4f}, "
            f"Train CE: {train_metrics['classification_loss']:.4f}, "
            f"Train Sparsity: {train_metrics['sparsity_loss']:.2f}, "
            f"Train Acc: {train_metrics['accuracy'] * 100:.2f}% | "
            f"Test Acc: {test_metrics['accuracy'] * 100:.2f}%"
        )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    final_eval = evaluate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
        lambda_sparsity=lambda_value,
    )

    gate_values = model.gate_values()
    sparsity_pct = model.sparsity_percentage(threshold=cfg.sparsity_threshold)
    total_params = gate_values.numel()
    pruned_params = int((gate_values < cfg.sparsity_threshold).sum().item())
    active_params = total_params - pruned_params

    per_lambda_json_path = cfg.results_dir / f"lambda_{lambda_value:.0e}.json"
    save_json(
        {
            "lambda": lambda_value,
            "best_epoch": best_epoch,
            "test_accuracy": final_eval["accuracy"] * 100.0,
            "classification_loss": final_eval["classification_loss"],
            "sparsity_loss": final_eval["sparsity_loss"],
            "sparsity_pct": sparsity_pct,
            "threshold": cfg.sparsity_threshold,
            "active_params": active_params,
            "pruned_params": pruned_params,
            "total_params": total_params,
            "checkpoint": str(checkpoint_path),
        },
        per_lambda_json_path,
    )

    return {
        "lambda": lambda_value,
        "best_epoch": best_epoch,
        "test_accuracy": final_eval["accuracy"] * 100.0,
        "classification_loss": final_eval["classification_loss"],
        "sparsity_loss": final_eval["sparsity_loss"],
        "sparsity_pct": sparsity_pct,
        "active_params": active_params,
        "pruned_params": pruned_params,
        "total_params": total_params,
        "checkpoint": str(checkpoint_path),
        "gate_values": gate_values,
    }


def build_markdown_table(results: List[Dict[str, float]]) -> str:
    lines = [
        "| Lambda | Test Accuracy (%) | Sparsity (%) | Pruned / Total | Active / Total |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            "| "
            f"{row['lambda']:.0e} | "
            f"{row['test_accuracy']:.2f} | "
            f"{row['sparsity_pct']:.2f} | "
            f"{row['pruned_params']} / {row['total_params']} | "
            f"{row['active_params']} / {row['total_params']} |"
        )
    return "\n".join(lines)


def write_report(results: List[Dict[str, float]], best_row: Dict[str, float], cfg=CONFIG) -> None:
    table = build_markdown_table(results)

    content = f"""# Self-Pruning Neural Network for CIFAR-10

## 1. Problem Overview
This project implements a feed-forward neural network (MLP) for CIFAR-10 where every dense-layer weight has a learnable gate. During training, the model optimizes both classification quality and gate sparsity, so unnecessary connections are softly pushed toward zero.

## 2. PrunableLinear Design
Each dense layer is replaced with `PrunableLinear(in_features, out_features)` containing:
- `weight` (trainable)
- `bias` (trainable)
- `gate_scores` (trainable, same shape as `weight`)

Forward pass:
1. `gates = sigmoid(gate_scores)`
2. `pruned_weights = weight * gates`
3. output via `F.linear(input, pruned_weights, bias)`

Because the gates are differentiable (sigmoid), gradients flow through both `weight` and `gate_scores`.

## 3. Why L1-Style Gate Penalty Encourages Sparsity
The sparsity term is the sum of all gate values:

`Sparsity Loss = sum(sigmoid(gate_scores))`

This behaves like an L1-style penalty on gate activations. Minimizing it encourages many gates to shrink toward 0, reducing effective active connections while still preserving differentiability.

## 4. Training Setup
- Dataset: CIFAR-10 (train/test from `torchvision.datasets`)
- Model: MLP with layers 3072 -> 512 -> 256 -> 10
- Optimizer: Adam
- Objective:
  - `Total Loss = CrossEntropy + lambda * SparsityLoss`
- Epochs: {cfg.epochs}
- Batch size: {cfg.batch_size}
- Lambdas: {cfg.lambda_values}
- Sparsity threshold for reporting: {cfg.sparsity_threshold}

## 5. Lambda Comparison
{table}

## 6. Best Model Discussion
Best model selected by highest test accuracy was lambda={best_row['lambda']:.0e}.
- Test Accuracy: {best_row['test_accuracy']:.2f}%
- Sparsity: {best_row['sparsity_pct']:.2f}%
- Pruned / Total: {best_row['pruned_params']} / {best_row['total_params']}

## 7. Accuracy vs Sparsity Trade-off
As lambda increases, the model receives stronger pressure to minimize gate activations, which generally increases sparsity. This often comes with some reduction in accuracy because fewer effective weights remain for representation learning.

The observed table should be read as a practical trade-off curve:
- smaller lambda -> usually better accuracy, lower sparsity
- larger lambda -> usually higher sparsity, possible accuracy drop

## 8. Limitations
- MLP on CIFAR-10 is a challenging baseline compared to CNNs.
- This project uses soft gates only; no hard pruning/retraining stage is included.
- Single-run results can vary with training budget and random seed.

## 9. Possible Improvements
- Add early stopping on test accuracy.
- Run multiple seeds and report mean/std.
- Add optional hard-threshold fine-tuning after gate learning.
- Compare against a non-prunable MLP baseline.
"""

    cfg.report_path.write_text(content, encoding="utf-8")


def main() -> None:
    cfg = CONFIG
    ensure_directories([cfg.checkpoints_dir, cfg.plots_dir, cfg.results_dir, cfg.data_dir])

    set_seed(cfg.seed, deterministic=cfg.deterministic)
    device = get_device()
    print(f"Using device: {device}")

    train_loader, test_loader = build_dataloaders(cfg)

    all_results: List[Dict[str, float]] = []

    for lambda_value in cfg.lambda_values:
        print("\n" + "=" * 80)
        print(f"Training model for lambda={lambda_value:.0e}")
        print("=" * 80)
        result = train_for_lambda(
            lambda_value=lambda_value,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            cfg=cfg,
        )
        all_results.append(result)

    all_results_sorted = sorted(all_results, key=lambda x: x["test_accuracy"], reverse=True)
    best_result = all_results_sorted[0]

    plot_gate_distribution(
        gates=best_result["gate_values"],
        save_path=cfg.plots_dir / "best_model_gate_distribution.png",
        title=f"Best Model Gate Distribution (lambda={best_result['lambda']:.0e})",
    )

    plot_lambda_tradeoff(
        results=all_results,
        save_path=cfg.plots_dir / "lambda_tradeoff.png",
    )

    csv_rows = []
    for row in all_results:
        csv_rows.append(
            {
                "lambda": row["lambda"],
                "best_epoch": row["best_epoch"],
                "test_accuracy": row["test_accuracy"],
                "sparsity_pct": row["sparsity_pct"],
                "classification_loss": row["classification_loss"],
                "sparsity_loss": row["sparsity_loss"],
                "pruned_params": row["pruned_params"],
                "active_params": row["active_params"],
                "total_params": row["total_params"],
                "checkpoint": row["checkpoint"],
            }
        )

    df = pd.DataFrame(csv_rows).sort_values(by="lambda")
    df.to_csv(cfg.results_csv_path, index=False)

    write_report(results=sorted(all_results, key=lambda x: x["lambda"]), best_row=best_result, cfg=cfg)

    print("\nTraining complete.")
    print(f"Results CSV: {cfg.results_csv_path}")
    print(f"Best gate histogram: {cfg.plots_dir / 'best_model_gate_distribution.png'}")
    print(f"Trade-off plot: {cfg.plots_dir / 'lambda_tradeoff.png'}")
    print(f"Report: {cfg.report_path}")

    print("\nSummary:")
    for row in sorted(all_results, key=lambda x: x["lambda"]):
        print(
            f"lambda={row['lambda']:.0e} | "
            f"test_acc={format_percent(row['test_accuracy'])} | "
            f"sparsity={format_percent(row['sparsity_pct'])} | "
            f"pruned={row['pruned_params']}/{row['total_params']}"
        )


if __name__ == "__main__":
    main()
