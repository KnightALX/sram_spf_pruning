"""
Pruning Engine - Netlist Simplification
=======================================

Implements redundancy-based netlist simplification:
1. Classify subgraphs using trained GCN
2. Cluster similar subgraphs
3. Select representatives
4. Generate pruned netlist

Author: Claude Code
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
import logging
import pickle
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from dspf_parser import DSPFGraph, Device, Net, Module
from graph_builder import CircuitGraphBuilder

logger = logging.getLogger(__name__)


@dataclass
class PruningResult:
    """Result of pruning operation."""
    original_device_count: int
    pruned_device_count: int
    original_net_count: int
    pruned_net_count: int

    removed_modules: List[str] = field(default_factory=list)
    kept_modules: List[str] = field(default_factory=list)

    redundancy_scores: Dict[str, float] = field(default_factory=dict)
    delay_deltas: Dict[str, float] = field(default_factory=dict)

    correlation_score: float = 0.0
    quality_score: float = 0.0


@dataclass
class ModuleCluster:
    """Cluster of similar modules."""
    cluster_id: int
    modules: List[str] = field(default_factory=list)
    representative: Optional[str] = None

    avg_redundancy: float = 0.0
    avg_delay_delta: float = 0.0


class PruningEngine:
    """
    Engine for pruning redundant subgraphs from DSPF netlist.

    Algorithm:
    1. Build graph representation
    2. Predict redundancy scores using GCN
    3. Cluster similar modules
    4. Select representatives
    5. Generate pruned netlist
    """

    def __init__(self, dspf: DSPFGraph, model_path: Optional[str] = None):
        self.dspf = dspf
        self.model_path = model_path

        # Graph builder
        self.builder = CircuitGraphBuilder(dspf)

        # Trained model
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Module analysis
        self.modules: Dict[str, Module] = {}
        self.redundancy_scores: Dict[str, float] = {}
        self.delay_deltas: Dict[str, float] = {}
        self.clusters: List[ModuleCluster] = []

        # Thresholds
        self.redundancy_threshold = 0.5
        self.delay_threshold = 0.02

    def load_model(self, model_path: str):
        """Load trained GCN model."""
        logger.info(f"[MODEL] Loading model: {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device)

        # Import model class
        from gnn_model.redundancy_gcn import RedundancyGCN

        config = checkpoint['config']
        self.model = RedundancyGCN(
            in_channels=config['in_channels'],
            hidden_channels=config['hidden_channels'],
            num_layers=config['num_layers'],
            dropout=config['dropout']
        )

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        logger.info(f"[MODEL] Model loaded successfully")

    def run(self,
            redundancy_threshold: float = 0.5,
            delay_threshold: float = 0.02,
            preserve_critical_paths: bool = True) -> PruningResult:
        """
        Run pruning pipeline.

        Args:
            redundancy_threshold: Min redundancy score to classify as redundant
            delay_threshold: Max delay impact allowed (fraction)
            preserve_critical_paths: If True, skip critical path modules

        Returns:
            PruningResult with statistics
        """
        logger.info("[PRUNE] Starting pruning pipeline")
        logger.info(f"[PRUNE] Redundancy threshold: {redundancy_threshold}")
        logger.info(f"[PRUNE] Delay threshold: {delay_threshold}")

        self.redundancy_threshold = redundancy_threshold
        self.delay_threshold = delay_threshold

        # Step 1: Classify modules
        self._classify_modules()

        # Step 2: Cluster similar modules
        self._cluster_modules()

        # Step 3: Select representatives
        self._select_representatives()

        # Step 4: Identify modules to remove
        to_remove = self._identify_removal_candidates(preserve_critical_paths)

        # Step 5: Generate result
        result = self._generate_result(to_remove)

        logger.info(f"[PRUNE] Complete: {result.original_device_count} -> {result.pruned_device_count} devices")
        logger.info(f"[PRUNE] Removed: {len(result.removed_modules)} modules")

        return result

    def _classify_modules(self):
        """Classify each module as redundant or not."""
        logger.info("[CLASSIFY] Classifying modules")

        self.modules = dict(self.dspf.hierarchy_map)

        if self.model is None:
            # Rule-based fallback
            self._rule_based_classification()
        else:
            # GCN-based classification
            self._gcn_based_classification()

        logger.info(f"[CLASSIFY] Classified {len(self.modules)} modules")

    def _rule_based_classification(self):
        """Fallback rule-based classification."""
        logger.info("[CLASSIFY] Using rule-based classification")

        for path, module in self.modules.items():
            # Rule: modules with similar device counts are potentially redundant
            device_count = len(module.devices)

            # Compute feature similarity within module
            if device_count < 2:
                redundancy = 0.0
            else:
                # Count unique cell types
                cell_types = set(d.cell_name for d in module.devices)
                type_diversity = len(cell_types) / device_count

                # Low diversity = high redundancy
                redundancy = 1.0 - type_diversity

            # Estimate delay impact from fan-out
            total_fanout = 0
            for dev in module.devices:
                for pin in dev.pins:
                    net_name = pin.net_name
                    if net_name in self.dspf.net_map:
                        net = self.dspf.net_map[net_name]
                        total_fanout += len(net.connections)

            delay_delta = total_fanout * 0.0001

            self.redundancy_scores[path] = redundancy
            self.delay_deltas[path] = delay_delta

    def _gcn_based_classification(self):
        """GCN-based classification using trained model."""
        logger.info("[CLASSIFY] Using GCN-based classification")

        self.model.eval()

        for path, module in self.modules.items():
            # Build subgraph data
            data = self._build_module_data(module)

            if data is None or data.x.size(0) == 0:
                self.redundancy_scores[path] = 0.0
                self.delay_deltas[path] = 0.0
                continue

            # Predict
            with torch.no_grad():
                data = data.to(self.device)
                redundancy, delay = self.model(data)

                self.redundancy_scores[path] = redundancy.item()
                self.delay_deltas[path] = abs(delay.item())

    def _build_module_data(self, module: Module):
        """Build PyG Data for a module."""
        from torch_geometric.data import Data

        devices = module.devices
        if not devices:
            return None

        device_names = [d.instance_name for d in devices]
        device_map = {name: i for i, name in enumerate(device_names)}

        # Collect nets
        net_names = set()
        for dev in devices:
            for pin in dev.pins:
                net_names.add(pin.net_name)

        net_map = {name: i + len(device_names) for i, name in enumerate(net_names)}

        # Build features
        dev_features = []
        for dev in devices:
            feat = dev.get_feature_vector()
            class_oh = self._device_class_oh(dev.device_type)
            feat = list(feat) + class_oh
            dev_features.append(np.array(feat, dtype=np.float32))

        net_features = []
        for net_name in net_names:
            if net_name in self.dspf.net_map:
                net = self.dspf.net_map[net_name]
                feat = net.get_feature_vector()
                type_oh = self._net_type_oh(net)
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
                    edge_attr.append(self._terminal_to_feature(pin.name))

        x = torch.tensor(np.array(all_features), dtype=torch.float32)

        if src:
            edge_index = torch.tensor([src, dst], dtype=torch.long)
            edge_attr = torch.tensor(np.array(edge_attr), dtype=torch.float32)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 4), dtype=torch.float32)

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        data.batch = torch.zeros(x.size(0), dtype=torch.long)

        return data

    def _terminal_to_feature(self, terminal: str) -> np.ndarray:
        if terminal == 'D':
            return np.array([1, 0, 0, 0], dtype=np.float32)
        elif terminal == 'G':
            return np.array([0, 1, 0, 0], dtype=np.float32)
        elif terminal == 'S':
            return np.array([0, 0, 1, 0], dtype=np.float32)
        elif terminal == 'B':
            return np.array([0, 0, 0, 1], dtype=np.float32)
        return np.array([0, 0, 0, 0], dtype=np.float32)

    def _device_class_oh(self, device_type: str) -> List[float]:
        classes = ['pfet', 'nfet', 'resistor', 'capacitor', 'other']
        oh = [0.0] * len(classes)
        if device_type in classes:
            oh[classes.index(device_type)] = 1.0
        else:
            oh[-1] = 1.0
        return oh

    def _net_type_oh(self, net) -> List[float]:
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

    def _cluster_modules(self):
        """Cluster similar modules based on structural features."""
        logger.info("[CLUSTER] Clustering modules")

        # Group by device type composition
        clusters: Dict[str, List[str]] = {}

        for path, module in self.modules.items():
            # Create cluster key based on device composition
            cell_types = tuple(sorted(set(d.cell_name for d in module.devices)))
            key = ','.join(cell_types)

            if key not in clusters:
                clusters[key] = []
            clusters[key].append(path)

        # Create ModuleCluster objects
        self.clusters = []
        for i, (key, paths) in enumerate(clusters.items()):
            if len(paths) < 2:
                continue  # Need at least 2 for redundancy

            cluster = ModuleCluster(
                cluster_id=i,
                modules=paths
            )

            # Compute average redundancy
            redundancies = [self.redundancy_scores.get(p, 0.0) for p in paths]
            cluster.avg_redundancy = np.mean(redundancies)

            # Compute average delay
            delays = [self.delay_deltas.get(p, 0.0) for p in paths]
            cluster.avg_delay_delta = np.mean(delays)

            self.clusters.append(cluster)

        logger.info(f"[CLUSTER] Created {len(self.clusters)} clusters")

    def _select_representatives(self):
        """Select representative module for each cluster."""
        logger.info("[REPRESENTATIVE] Selecting representatives")

        for cluster in self.clusters:
            if not cluster.modules:
                continue

            # Select: minimize delay impact
            best_path = None
            best_delay = float('inf')

            for path in cluster.modules:
                delay = self.delay_deltas.get(path, float('inf'))
                if delay < best_delay:
                    best_delay = delay
                    best_path = path

            cluster.representative = best_path

        logger.info(f"[REPRESENTATIVE] Selected {sum(1 for c in self.clusters if c.representative)} representatives")

    def _identify_removal_candidates(self, preserve_critical_paths: bool) -> Set[str]:
        """Identify modules to remove."""
        logger.info("[REMOVE] Identifying removal candidates")

        to_remove = set()

        for cluster in self.clusters:
            if cluster.representative is None:
                continue

            # All modules except representative are candidates for removal
            for path in cluster.modules:
                if path == cluster.representative:
                    continue

                # Check redundancy score
                redundancy = self.redundancy_scores.get(path, 0.0)
                if redundancy < self.redundancy_threshold:
                    continue

                # Check delay constraint
                delay = self.delay_deltas.get(path, 0.0)
                if delay > self.delay_threshold:
                    continue

                to_remove.add(path)

        logger.info(f"[REMOVE] Identified {len(to_remove)} modules for removal")
        return to_remove

    def _generate_result(self, to_remove: Set[str]) -> PruningResult:
        """Generate pruning result."""
        result = PruningResult(
            original_device_count=len(self.dspf.all_devices),
            pruned_device_count=0,
            original_net_count=len(self.dspf.all_nets),
            pruned_net_count=0,
            removed_modules=list(to_remove),
            kept_modules=[],
            redundancy_scores=self.redundancy_scores.copy(),
            delay_deltas=self.delay_deltas.copy()
        )

        # Calculate pruned counts
        removed_devices = 0
        for path in to_remove:
            if path in self.modules:
                module = self.modules[path]
                removed_devices += len(module.devices)

        result.pruned_device_count = result.original_device_count - removed_devices

        # Calculate kept modules
        result.kept_modules = [p for p in self.modules.keys() if p not in to_remove]

        return result

    def get_pruned_dspf(self, to_remove: Set[str]) -> DSPFGraph:
        """
        Generate pruned DSPF with redundant modules removed.

        Note: This creates a simplified DSPF with representative modules only.
        For full netlist pruning, more sophisticated replacement logic is needed.
        """
        logger.info(f"[PRUNE] Generating pruned DSPF")

        # For now, just mark modules as removed
        # Full implementation would clone devices/nets and filter

        pruned = DSPFGraph()
        pruned.design_name = self.dspf.design_name + "_pruned"
        pruned.source_file = self.dspf.source_file

        # Filter devices
        kept_devices = []
        for device in self.dspf.all_devices:
            hierarchy = device.get_hierarchy()
            if hierarchy not in to_remove:
                kept_devices.append(device)

        pruned.all_devices = kept_devices

        # Filter nets (keep nets that connect kept devices)
        kept_device_names = {d.instance_name for d in kept_devices}
        kept_nets = []

        for net in self.dspf.all_nets:
            # Keep if has connections to kept devices
            has_keep = any(dev for dev, pin in net.connections if dev in kept_device_names)
            if has_keep:
                kept_nets.append(net)

        pruned.all_nets = kept_nets

        logger.info(f"[PRUNE] Pruned DSPF: {len(kept_devices)} devices, {len(kept_nets)} nets")

        return pruned


def write_pruned_spf(dspf: DSPFGraph, output_path: str):
    """Write pruned DSPF to SPF format."""
    logger.info(f"[WRITE] Writing pruned SPF: {output_path}")

    lines = []
    lines.append(f"* Pruned DSPF: {dspf.design_name}")
    lines.append(f"* Source: {dspf.source_file}")
    lines.append(".HEADER " + dspf.design_name)
    lines.append("")

    # Group devices by hierarchy
    by_hierarchy: Dict[str, List[Device]] = {}
    for device in dspf.all_devices:
        h = device.get_hierarchy()
        if h not in by_hierarchy:
            by_hierarchy[h] = []
        by_hierarchy[h].append(device)

    # Write devices
    for hierarchy, devices in sorted(by_hierarchy.items()):
        for device in devices:
            pins = ' '.join(f"{p.net_name}" for p in device.pins)
            model = device.cell_name

            params = []
            if device.params:
                if device.params.L:
                    params.append(f"L={device.params.L}")
                if device.params.W:
                    params.append(f"W={device.params.W}")
                if device.params.nfin:
                    params.append(f"nfin={device.params.nfin}")

            param_str = ' '.join(params) if params else ''

            line = f"{device.instance_name} {pins} {model}"
            if param_str:
                line += f" {param_str}"

            lines.append(line)

    # Write nets
    for net in dspf.all_nets[:20]:  # Limit for brevity
        lines.append(f"*|NET {net.name} {net.total_cap:.4e}")

    lines.append(".NET END")
    lines.append(".END")

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    logger.info(f"[WRITE] Wrote {len(lines)} lines")


if __name__ == '__main__':
    # Test
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Input .pkl file')
    parser.add_argument('--model', help='Model file (.pt)')
    parser.add_argument('--output', help='Output .pkl file')

    args = parser.parse_args()

    # Load
    with open(args.input, 'rb') as f:
        dspf = pickle.load(f)

    # Run pruning
    engine = PruningEngine(dspf, args.model)
    result = engine.run()

    print(f"\nOriginal: {result.original_device_count} devices")
    print(f"Pruned: {result.pruned_device_count} devices")
    print(f"Removed: {len(result.removed_modules)} modules")
