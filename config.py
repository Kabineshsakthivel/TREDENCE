"""Central configuration for self-pruning CIFAR-10 experiments."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class Config:
    # Reproducibility
    seed: int = 42
    deterministic: bool = True

    # Data
    data_dir: Path = Path("data")
    batch_size: int = 128
    num_workers: int = 2
    pin_memory: bool = True

    # Model
    input_dim: int = 3 * 32 * 32
    hidden_sizes: List[int] = field(default_factory=lambda: [512, 256])
    output_dim: int = 10
    dropout_p: float = 0.1

    # Optimization
    epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    optimizer_betas: tuple = (0.9, 0.999)

    # Sparsity
    lambda_values: List[float] = field(default_factory=lambda: [1e-5, 1e-4, 1e-3])
    sparsity_threshold: float = 1e-2

    # Checkpointing and outputs
    output_dir: Path = Path(".")
    checkpoints_dir: Path = Path("checkpoints")
    plots_dir: Path = Path("plots")
    results_dir: Path = Path("results")
    results_csv_path: Path = Path("results/results.csv")
    report_path: Path = Path("report.md")


CONFIG = Config()
