"""
Training Script for Redundancy GCN
=================================

Complete training pipeline for the redundancy classifier.

Usage:
    python -m gnn_model.train --input graph.pkl --epochs 100 --output model.pt
"""

import argparse
import pickle
import logging
import datetime
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch_geometric.data import Data, DataLoader

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dspf_parser import parse_dspf, DSPFGraph
from graph_builder import CircuitGraphBuilder
from gnn_model.redundancy_gcn import (
    RedundancyGCN, GCNTrainer, RedundancyDataset, create_training_batch
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def load_or_parse_dspf(input_path: str) -> DSPFGraph:
    """Load parsed DSPF from pickle or parse from SPF."""
    input_path = Path(input_path)

    if input_path.suffix == '.pkl':
        logger.info(f"[DATA] Loading from pickle: {input_path}")
        with open(input_path, 'rb') as f:
            return pickle.load(f)
    elif input_path.suffix in ('.spf', '.gz'):
        logger.info(f"[DATA] Parsing SPF: {input_path}")
        return parse_dspf(str(input_path))
    else:
        raise ValueError(f"Unknown file type: {input_path}")


def extract_subgraphs(dspf: DSPFGraph,
                      min_subgraph_size: int = 3,
                      max_subgraph_size: int = 50) -> List[Data]:
    """
    Extract subgraphs for training from the DSPF.

    Each subgraph represents a module hierarchy.
    """
    logger.info("[DATA] Extracting subgraphs")

    builder = CircuitGraphBuilder(dspf)
    subgraphs = []

    # Extract subgraph for each module
    for path, module in dspf.hierarchy_map.items():
        devices = module.devices

        # Skip if too small or too large
        if len(devices) < min_subgraph_size or len(devices) > max_subgraph_size:
            continue

        # Build subgraph for this module
        data = _build_subgraph_data(builder, devices, path)
        if data is not None and data.x.size(0) > 0:
            subgraphs.append(data)

    logger.info(f"[DATA] Extracted {len(subgraphs)} subgraphs")
    return subgraphs


def _build_subgraph_data(builder: CircuitGraphBuilder,
                        devices: List,
                        path: str) -> Data:
    """Build PyG Data for a set of devices."""
    # Get device names
    device_names = [d.instance_name for d in devices]
    device_map = {name: i for i, name in enumerate(device_names)}

    # Collect all nets connected to these devices
    net_names = set()
    for dev in devices:
        for pin in dev.pins:
            net_names.add(pin.net_name)

    net_map = {name: i + len(device_names) for i, name in enumerate(net_names)}

    # Build features
    dev_features = []
    for dev in devices:
        feat = dev.get_feature_vector()
        class_oh = _device_class_oh(dev.device_type)
        feat = list(feat) + class_oh
        dev_features.append(np.array(feat, dtype=np.float32))

    net_features = []
    for net_name in net_names:
        if net_name in builder.dspf.net_map:
            net = builder.dspf.net_map[net_name]
            feat = net.get_feature_vector()
            type_oh = _net_type_oh(net)
            feat = list(feat) + type_oh
        else:
            feat = [0.0] * 11
        net_features.append(np.array(feat, dtype=np.float32))

    all_features = dev_features + net_features

    # Build edges
    src = []
    dst = []
    edge_attr = []

    for dev in devices:
        dev_id = device_map[dev.instance_name]
        for pin in dev.pins:
            net_name = pin.net_name
            if net_name in net_map:
                net_id = net_map[net_name]
                src.append(dev_id)
                dst.append(net_id)
                edge_attr.append(_terminal_to_feature(pin.name))

    x = torch.tensor(np.array(all_features), dtype=torch.float32)

    if src:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(np.array(edge_attr), dtype=torch.float32)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 4), dtype=torch.float32)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    data.module_path = path
    data.batch = torch.zeros(x.size(0), dtype=torch.long)

    return data


def _terminal_to_feature(terminal: str) -> np.ndarray:
    if terminal == 'D':
        return np.array([1, 0, 0, 0], dtype=np.float32)
    elif terminal == 'G':
        return np.array([0, 1, 0, 0], dtype=np.float32)
    elif terminal == 'S':
        return np.array([0, 0, 1, 0], dtype=np.float32)
    elif terminal == 'B':
        return np.array([0, 0, 0, 1], dtype=np.float32)
    return np.array([0, 0, 0, 0], dtype=np.float32)


def _device_class_oh(device_type: str) -> List[float]:
    classes = ['pfet', 'nfet', 'resistor', 'capacitor', 'other']
    oh = [0.0] * len(classes)
    if device_type in classes:
        oh[classes.index(device_type)] = 1.0
    else:
        oh[-1] = 1.0
    return oh


def _net_type_oh(net) -> List[float]:
    oh = [0.0] * 6
    if net.is_power:
        oh[0] = 1.0
    elif net.is_ground:
        oh[1] = 1.0
    elif net.is_input:
        oh[2] = 1.0
    elif net.is_output:
        oh[3] = 1.0
    elif net.is_inout:
        oh[4] = 1.0
    else:
        oh[5] = 1.0
    return oh


def generate_labels(subgraphs: List[Data],
                   similarity_threshold: float = 0.8) -> Tuple[List[int], List[float]]:
    """
    Generate pseudo-labels for training.

    Strategy:
    - Subgraph is redundant if similar to >=1 other subgraph
    - Similarity measured by cosine distance of mean features
    - Delay delta estimated from subgraph size and connectivity
    """
    logger.info("[LABEL] Generating pseudo-labels")

    labels = []
    delay_deltas = []

    # Compute feature statistics for each subgraph
    subgraph_stats = []
    for data in subgraphs:
        x = data.x.numpy()
        feat_mean = x.mean(axis=0)
        feat_std = x.std(axis=0)
        num_nodes = x.shape[0]
        num_edges = data.edge_index.shape[1] // 2 if data.edge_index.shape[1] > 0 else 0

        subgraph_stats.append({
            'mean': feat_mean,
            'std': feat_std,
            'nodes': num_nodes,
            'edges': num_edges
        })

    # Compute pairwise similarity
    n = len(subgraphs)
    similarity_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            mean_i = subgraph_stats[i]['mean']
            mean_j = subgraph_stats[j]['mean']

            # Cosine similarity
            cos_sim = np.dot(mean_i, mean_j) / (
                np.linalg.norm(mean_i) * np.linalg.norm(mean_j) + 1e-8
            )

            similarity_matrix[i, j] = cos_sim
            similarity_matrix[j, i] = cos_sim

    # Label each subgraph
    for i in range(n):
        # Count similar subgraphs
        similar_count = np.sum(similarity_matrix[i] > similarity_threshold) - 1  # Exclude self

        # Also check device type overlap
        nodes_i = subgraph_stats[i]['nodes']

        # Redundant if similar to at least one other
        is_redundant = 1 if similar_count >= 1 else 0

        # Delay delta: larger subgraphs with more edges have higher delay
        delay_delta = (subgraph_stats[i]['nodes'] * 0.001 +
                      subgraph_stats[i]['edges'] * 0.0001)

        labels.append(is_redundant)
        delay_deltas.append(float(delay_delta))

    # Log label distribution
    n_redundant = sum(labels)
    n_non_redundant = len(labels) - n_redundant
    logger.info(f"[LABEL] Redundant: {n_redundant}, Non-redundant: {n_non_redundant}")

    return labels, delay_deltas


def train_model(train_data: List[Data],
                val_data: List[Data],
                labels: List[int],
                delay_deltas: List[float],
                val_labels: List[int],
                val_delays: List[float],
                args) -> Tuple[RedundancyGCN, dict]:
    """Train the GCN model."""
    logger.info(f"[TRAIN] Starting training")
    logger.info(f"[TRAIN] Train: {len(train_data)}, Val: {len(val_data)}")

    # Determine feature dimension
    in_channels = train_data[0].x.shape[1] if train_data else 15
    logger.info(f"[TRAIN] Input channels: {in_channels}")

    # Create model
    model = RedundancyGCN(
        in_channels=in_channels,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        dropout=args.dropout
    )

    logger.info(f"[TRAIN] Model parameters: {sum(p.numel() for p in model.parameters())}")

    # Create trainer
    trainer = GCNTrainer(model, lr=args.lr, weight_decay=args.weight_decay)

    # Create DataLoaders
    from torch_geometric.data import DataLoader
    train_loader = DataLoader(train_data, batch_size=min(32, len(train_data)), shuffle=True)
    val_loader = DataLoader(val_data, batch_size=min(32, len(val_data)), shuffle=False)

    # Training loop
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0

    for epoch in range(args.epochs):
        # Train
        train_metrics = trainer.train_epoch(train_loader)
        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['acc'])

        # Validate
        val_metrics = trainer.evaluate(val_loader)
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['acc'])

        # Log
        if (epoch + 1) % 10 == 0 or epoch == 0:
            logger.info(
                f"[TRAIN] Epoch {epoch+1}/{args.epochs} - "
                f"Train Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['acc']:.4f} - "
                f"Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['acc']:.4f}"
            )

        # Save best
        if val_metrics['acc'] > best_val_acc:
            best_val_acc = val_metrics['acc']
            best_state = model.state_dict().copy()

    # Restore best
    model.load_state_dict(best_state)

    logger.info(f"[TRAIN] Best val accuracy: {best_val_acc:.4f}")

    return model, history


def save_model(model: RedundancyGCN, history: dict, args):
    """Save trained model."""
    logger.info(f"[SAVE] Saving model to: {args.output}")

    torch.save({
        'model_state_dict': model.state_dict(),
        'config': {
            'in_channels': model.in_channels,
            'hidden_channels': model.hidden_channels,
            'num_layers': model.num_layers,
            'dropout': model.dropout
        },
        'history': history,
        'args': vars(args)
    }, args.output)

    logger.info(f"[SAVE] Model saved")


def main():
    parser = argparse.ArgumentParser(description='Train Redundancy GCN')

    # Input/Output
    parser.add_argument('--input', '-i', required=True, help='Input .pkl or .spf file')
    parser.add_argument('--output', '-o', default='redundancy_model.pt', help='Output model file')

    # Training
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--val_split', type=float, default=0.2, help='Validation split')

    # Model
    parser.add_argument('--hidden_channels', type=int, default=64, help='Hidden channels')
    parser.add_argument('--num_layers', type=int, default=3, help='Number of GNN layers')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')

    # Labeling
    parser.add_argument('--similarity_threshold', type=float, default=0.8, help='Similarity threshold')

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("REDUNDANCY GCN TRAINING")
    logger.info("=" * 60)
    logger.info(f"Input: {args.input}")
    logger.info(f"Output: {args.output}")
    logger.info(f"Epochs: {args.epochs}")

    start_time = datetime.datetime.now()

    # Load data
    dspf = load_or_parse_dspf(args.input)

    # Extract subgraphs
    subgraphs = extract_subgraphs(dspf)

    if len(subgraphs) < 10:
        logger.error(f"[ERROR] Not enough subgraphs: {len(subgraphs)}")
        logger.info("[INFO] Need at least 10 subgraphs for training")
        sys.exit(1)

    # Generate labels
    labels, delay_deltas = generate_labels(subgraphs, args.similarity_threshold)

    # Split train/val
    np.random.seed(42)
    indices = np.random.permutation(len(subgraphs))
    split = int(len(subgraphs) * (1 - args.val_split))

    train_indices = indices[:split]
    val_indices = indices[split:]

    train_data = [subgraphs[i] for i in train_indices]
    val_data = [subgraphs[i] for i in val_indices]
    train_labels = [labels[i] for i in train_indices]
    val_labels = [labels[i] for i in val_indices]
    train_delays = [delay_deltas[i] for i in train_indices]
    val_delays = [delay_deltas[i] for i in val_indices]

    # Add labels to data
    for i, data in enumerate(train_data):
        data.y_redundancy = torch.tensor([train_labels[i]], dtype=torch.long)
        data.y_delay_delta = torch.tensor([train_delays[i]], dtype=torch.float)

    for i, data in enumerate(val_data):
        data.y_redundancy = torch.tensor([val_labels[i]], dtype=torch.long)
        data.y_delay_delta = torch.tensor([val_delays[i]], dtype=torch.float)

    # Train
    model, history = train_model(
        train_data, val_data,
        train_labels, train_delays,
        val_labels, val_delays,
        args
    )

    # Save
    save_model(model, history, args)

    elapsed = (datetime.datetime.now() - start_time).total_seconds()
    logger.info(f"[DONE] Training completed in {elapsed:.1f}s")


if __name__ == '__main__':
    main()
