"""Model definitions for the self-pruning MLP on CIFAR-10."""

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrunableLinear(nn.Module):
    """Linear layer with learnable soft gates for each weight."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

        # Start gates mostly open so the model can first learn useful structure.
        nn.init.normal_(self.gate_scores, mean=2.0, std=0.1)

    def gates(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = self.gates()
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)


class PrunableMLP(nn.Module):
    """Simple feed-forward classifier using only PrunableLinear dense layers."""

    def __init__(
        self,
        input_dim: int = 3 * 32 * 32,
        hidden_sizes: List[int] = None,
        output_dim: int = 10,
        dropout_p: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [512, 256]

        self.fc1 = PrunableLinear(input_dim, hidden_sizes[0])
        self.fc2 = PrunableLinear(hidden_sizes[0], hidden_sizes[1])
        self.fc3 = PrunableLinear(hidden_sizes[1], output_dim)

        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = self.relu(x)

        x = self.fc3(x)
        return x

    def prunable_layers(self) -> List[PrunableLinear]:
        return [self.fc1, self.fc2, self.fc3]

    def all_gates(self) -> List[torch.Tensor]:
        return [layer.gates() for layer in self.prunable_layers()]

    def sparsity_loss(self) -> torch.Tensor:
        return torch.stack([g.sum() for g in self.all_gates()]).sum()

    def sparsity_percentage(self, threshold: float = 1e-2) -> float:
        with torch.no_grad():
            gates = torch.cat([g.reshape(-1) for g in self.all_gates()], dim=0)
            total = gates.numel()
            sparse = (gates < threshold).sum().item()
            return 100.0 * sparse / total

    def gate_values(self) -> torch.Tensor:
        with torch.no_grad():
            return torch.cat([g.reshape(-1) for g in self.all_gates()], dim=0).cpu()
