"""
GCN Redundancy Classifier - GNN4IC Inspired
============================================

Graph Neural Network for detecting redundant subgraphs in DSPF netlists.

Reference:
- GNN4IC (DfX-NYUAD): Heterogeneous graph + node classification
- ParaGraph (NVIDIA): Layout parasitic prediction
- GraphSAGE with attention for circuit analysis

Author: Claude Code
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch
from typing import List, Tuple, Optional, Dict
import numpy as np
import logging

logger = logging.getLogger(__name__)


class RedundancyGCN(nn.Module):
    """
    GraphSAGE-based Redundancy Classifier.

    Architecture:
    1. Input embedding layer
    2. Multiple GraphSAGE convolution layers
    3. Global pooling (mean + max)
    4. Dual output heads:
       - Redundancy: Binary classification
       - Delay: Regression for delay delta
    """

    def __init__(self,
                 in_channels: int = 15,
                 hidden_channels: int = 64,
                 num_layers: int = 3,
                 dropout: float = 0.3):
        super().__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.dropout = dropout

        # Input embedding
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # GraphSAGE convolution layers
        self.convs = nn.ModuleList()
        self.self_norms = nn.ModuleList()

        for _ in range(num_layers):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
            self.self_norms.append(nn.BatchNorm1d(hidden_channels))

        # Residual projections
        self.residual_proj = nn.ModuleList()
        for _ in range(num_layers - 1):
            self.residual_proj.append(nn.Linear(hidden_channels, hidden_channels))

        # Output heads
        self.redundancy_head = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        self.delay_head = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            data: PyG Data with x, edge_index, edge_attr, batch

        Returns:
            redundancy_scores: [1] - probability of being redundant
            delay_deltas: [1] - estimated delay change
        """
        x = data.x
        edge_index = data.edge_index
        batch = data.batch if hasattr(data, 'batch') else torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # Input projection
        h = self.input_proj(x)

        # GraphSAGE layers
        for i, (conv, norm) in enumerate(zip(self.convs, self.self_norms)):
            h_new = conv(h, edge_index)
            h_new = norm(h_new)
            h_new = F.relu(h_new)
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)

            if i > 0 and h.size(-1) == h_new.size(-1):
                h_new = h_new + self.residual_proj[i-1](h)

            h = h_new

        # Global pooling
        h_mean = global_mean_pool(h, batch)
        h_max = global_max_pool(h, batch)
        graph_embedding = torch.cat([h_mean, h_max], dim=1)

        # Output
        redundancy_scores = self.redundancy_head(graph_embedding)
        delay_deltas = self.delay_head(graph_embedding)

        return redundancy_scores, delay_deltas


class GCNTrainer:
    """Trainer for RedundancyGCN."""

    def __init__(self, model: RedundancyGCN, lr: float = 0.001, weight_decay: float = 1e-4):
        self.model = model
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.bce_loss = nn.BCELoss()
        self.mse_loss = nn.MSELoss()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def train_epoch(self, dataloader) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        total_acc = 0
        num_batches = 0

        for batch in dataloader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()

            redundancy_pred, delay_pred = self.model(batch)
            redundancy_labels = batch.y_redundancy.unsqueeze(1).float()

            redundancy_loss = self.bce_loss(redundancy_pred, redundancy_labels)

            mask = redundancy_labels > 0.5
            if mask.sum() > 0:
                delay_labels = batch.y_delay_delta.unsqueeze(1).float()
                delay_loss = self.mse_loss(delay_pred[mask], delay_labels[mask])
            else:
                delay_loss = torch.tensor(0.0, device=self.device)

            loss = redundancy_loss + 0.1 * delay_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            preds = (redundancy_pred > 0.5).float()
            acc = (preds == redundancy_labels).float().mean()
            total_acc += acc.item()
            num_batches += 1

        return {'loss': total_loss / num_batches, 'acc': total_acc / num_batches}

    @torch.no_grad()
    def evaluate(self, dataloader) -> Dict[str, float]:
        """Evaluate model."""
        self.model.eval()
        total_loss = 0
        total_acc = 0
        num_batches = 0

        for batch in dataloader:
            batch = batch.to(self.device)
            redundancy_pred, _ = self.model(batch)
            redundancy_labels = batch.y_redundancy.unsqueeze(1).float()

            loss = self.bce_loss(redundancy_pred, redundancy_labels)
            total_loss += loss.item()

            preds = (redundancy_pred > 0.5).float()
            acc = (preds == redundancy_labels).float().mean()
            total_acc += acc.item()
            num_batches += 1

        return {'loss': total_loss / num_batches, 'acc': total_acc / num_batches}


class RedundancyDataset:
    """Dataset for redundancy classification."""

    def __init__(self, data_list: List[Data], labels: Optional[List[int]] = None):
        self.data_list = data_list
        self.labels = labels

    def __len__(self) -> int:
        return len(self.data_list)

    def __getitem__(self, idx: int) -> Data:
        data = self.data_list[idx]
        if self.labels is not None:
            data.y_redundancy = torch.tensor([self.labels[idx]], dtype=torch.long)
            data.y_delay_delta = torch.tensor([0.001 * idx], dtype=torch.float)
        return data

    @staticmethod
    def generate_pseudo_labels(data_list: List[Data], threshold: float = 0.85) -> Tuple[List[int], List[float]]:
        """Generate pseudo-labels based on structural similarity."""
        labels = []
        delay_deltas = []

        for i, data in enumerate(data_list):
            x = data.x.numpy()
            feat_mean = x.mean(axis=0)

            similar_count = 0
            for j, other_data in enumerate(data_list):
                if i == j:
                    continue

                other_mean = other_data.x.numpy().mean(axis=0)
                cos_sim = np.dot(feat_mean, other_mean) / (
                    np.linalg.norm(feat_mean) * np.linalg.norm(other_mean) + 1e-8
                )

                if cos_sim > threshold:
                    similar_count += 1

            is_redundant = 1 if similar_count >= 1 else 0
            labels.append(is_redundant)
            delay_deltas.append(data.x.size(0) * 0.001)

        return labels, delay_deltas


def create_training_batch(data_list: List[Data], labels: List[int], delay_deltas: List[float]) -> Batch:
    """Create training batch."""
    for i, data in enumerate(data_list):
        data.y_redundancy = torch.tensor([labels[i]], dtype=torch.long)
        data.y_delay_delta = torch.tensor([delay_deltas[i]], dtype=torch.float)

    return Batch.from_data_list(data_list)


if __name__ == '__main__':
    # Quick test
    model = RedundancyGCN(in_channels=15)
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}")

    x = torch.randn(10, 15)
    edge_index = torch.randint(0, 10, (2, 30))
    data = Data(x=x, edge_index=edge_index, batch=torch.zeros(10, dtype=torch.long))

    redundancy, delay = model(data)
    print(f"Redundancy: {redundancy.item():.4f}, Delay: {delay.item():.6f}")
