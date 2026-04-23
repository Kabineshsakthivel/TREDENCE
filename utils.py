"""Utility helpers for training, evaluation, metrics, and plotting."""

import json
import random
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_directories(paths: List[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    correct = (preds == targets).sum().item()
    return correct / targets.size(0)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    lambda_sparsity: float,
) -> Dict[str, float]:
    model.train()

    running_total_loss = 0.0
    running_cls_loss = 0.0
    running_sparsity_loss = 0.0
    running_correct = 0
    running_samples = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        cls_loss = criterion(logits, labels)
        sparsity_loss = model.sparsity_loss()
        total_loss = cls_loss + lambda_sparsity * sparsity_loss

        total_loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_total_loss += total_loss.item() * batch_size
        running_cls_loss += cls_loss.item() * batch_size
        running_sparsity_loss += sparsity_loss.item() * batch_size
        running_correct += (logits.argmax(dim=1) == labels).sum().item()
        running_samples += batch_size

    return {
        "total_loss": running_total_loss / running_samples,
        "classification_loss": running_cls_loss / running_samples,
        "sparsity_loss": running_sparsity_loss / running_samples,
        "accuracy": running_correct / running_samples,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    lambda_sparsity: float,
) -> Dict[str, float]:
    model.eval()

    running_total_loss = 0.0
    running_cls_loss = 0.0
    running_sparsity_loss = 0.0
    running_correct = 0
    running_samples = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        cls_loss = criterion(logits, labels)
        sparsity_loss = model.sparsity_loss()
        total_loss = cls_loss + lambda_sparsity * sparsity_loss

        batch_size = labels.size(0)
        running_total_loss += total_loss.item() * batch_size
        running_cls_loss += cls_loss.item() * batch_size
        running_sparsity_loss += sparsity_loss.item() * batch_size
        running_correct += (logits.argmax(dim=1) == labels).sum().item()
        running_samples += batch_size

    return {
        "total_loss": running_total_loss / running_samples,
        "classification_loss": running_cls_loss / running_samples,
        "sparsity_loss": running_sparsity_loss / running_samples,
        "accuracy": running_correct / running_samples,
    }


def format_percent(x: float) -> str:
    return f"{x:.2f}%"


def plot_gate_distribution(gates: torch.Tensor, save_path: Path, title: str) -> None:
    values = gates.detach().cpu().numpy()
    plt.figure(figsize=(8, 5))
    plt.hist(values, bins=50, edgecolor="black", alpha=0.8)
    plt.xlabel("Gate value (sigmoid(gate_scores))")
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=160)
    plt.close()


def plot_lambda_tradeoff(results: List[Dict[str, float]], save_path: Path) -> None:
    lambdas = [r["lambda"] for r in results]
    accuracies = [r["test_accuracy"] for r in results]
    sparsities = [r["sparsity_pct"] for r in results]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(lambdas, accuracies, marker="o", color="tab:blue", label="Test Accuracy")
    ax1.set_xscale("log")
    ax1.set_xlabel("Lambda (log scale)")
    ax1.set_ylabel("Test Accuracy (%)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(lambdas, sparsities, marker="s", color="tab:red", label="Sparsity")
    ax2.set_ylabel("Sparsity (%)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    plt.title("Lambda vs Accuracy/Sparsity Trade-off")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=160)
    plt.close(fig)


def save_json(data: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
