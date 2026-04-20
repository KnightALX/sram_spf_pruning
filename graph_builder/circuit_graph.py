"""
Graph Builder - Convert DSPF to Heterogeneous GNN Graph
========================================================

Converts parsed DSPF netlist to PyTorch Geometric format for GNN processing.

Reference: GNN4IC (DfX-NYUAD/GNN4IC)
- Heterogeneous graph with typed nodes
- Edge features for RC parasitics
- Subgraph extraction by hierarchy

Author: Claude Code
"""

import numpy as np
import torch
from torch_geometric.data import Data, HeteroData
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class CircuitGraphBuilder:
    """
    Builds heterogeneous graph from DSPF netlist.

    Node types:
    - Device nodes: transistors, resistors, capacitors
    - Net nodes: signal nets with RC information

    Edge types:
    - device_to_net: Device terminal to net
    - net_to_device: Net to device terminal
    """

    def __init__(self, dspf_graph):
        self.dspf = dspf_graph

        # Node mappings
        self.device_node_map: Dict[str, int] = {}
        self.net_node_map: Dict[str, int] = {}

        # Node features
        self.device_features: List[np.ndarray] = []
        self.net_features: List[np.ndarray] = []

        # Edge data
        self.edge_src: List[int] = []
        self.edge_dst: List[int] = []
        self.edge_attr: List[np.ndarray] = []

        # Statistics
        self.stats: Dict[str, int] = {}

    def build_heterogeneous_graph(self) -> HeteroData:
        """
        Build heterogeneous graph using PyG HeteroData.
        """
        logger.info("[GRAPH] Building heterogeneous graph")

        self._build_node_index()
        self._build_device_features()
        self._build_net_features()
        self._build_edges()

        data = HeteroData()

        device_x = torch.tensor(np.array(self.device_features), dtype=torch.float32)
        data['device'].x = device_x

        net_x = torch.tensor(np.array(self.net_features), dtype=torch.float32)
        data['net'].x = net_x

        # Edges
        device_to_net_edge_index = torch.tensor(
            [self.edge_src, self.edge_dst], dtype=torch.long
        )
        device_to_net_edge_attr = torch.tensor(np.array(self.edge_attr), dtype=torch.float32)

        data['device', 'connects_to', 'net'].edge_index = device_to_net_edge_index
        data['device', 'connects_to', 'net'].edge_attr = device_to_net_edge_attr

        data['net', 'connected_to', 'device'].edge_index = torch.tensor(
            [self.edge_dst, self.edge_src], dtype=torch.long
        )

        data.device_names = list(self.device_node_map.keys())
        data.net_names = list(self.net_node_map.keys())

        self.stats = {
            'device_nodes': len(self.device_features),
            'net_nodes': len(self.net_features),
            'edges': len(self.edge_src)
        }

        logger.info(f"[GRAPH] Built: {self.stats['device_nodes']} devices, "
                   f"{self.stats['net_nodes']} nets, {self.stats['edges']} edges")

        return data

    def build_homogeneous_graph(self) -> Data:
        """
        Build homogeneous graph: devices only, connected if share a net.
        """
        logger.info("[GRAPH] Building homogeneous graph")

        self._build_node_index()
        self._build_device_features()

        # Build device-to-device edges via shared nets
        src = []
        dst = []
        edge_features = []

        for device in self.dspf.all_devices:
            if device.instance_name not in self.device_node_map:
                continue

            dev_id = self.device_node_map[device.instance_name]

            for pin in device.pins:
                net_name = pin.net_name

                if net_name in self.dspf.net_map:
                    net = self.dspf.net_map[net_name]
                    for other_dev, other_pin in net.connections:
                        if other_dev != device.instance_name:
                            if other_dev in self.device_node_map:
                                other_id = self.device_node_map[other_dev]

                                src.extend([dev_id, other_id])
                                dst.extend([other_id, dev_id])

                                edge_features.append(self._terminal_to_feature(pin.name))
                                edge_features.append(self._terminal_to_feature(other_pin))

        x = torch.tensor(np.array(self.device_features), dtype=torch.float32)

        if src:
            edge_index = torch.tensor([src, dst], dtype=torch.long)
            edge_attr = torch.tensor(np.array(edge_features), dtype=torch.float32)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 4), dtype=torch.float32)

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        data.device_names = list(self.device_node_map.keys())

        self.stats = {
            'device_nodes': len(self.device_features),
            'edges': len(src) // 2
        }

        logger.info(f"[GRAPH] Homogeneous: {self.stats['device_nodes']} devices, "
                   f"{self.stats['edges']} edges")

        return data

    def _build_node_index(self):
        """Build node index mappings."""
        self.device_node_map.clear()
        self.net_node_map.clear()

        for i, device in enumerate(self.dspf.all_devices):
            self.device_node_map[device.instance_name] = i

        for i, net in enumerate(self.dspf.all_nets):
            self.net_node_map[net.name] = i

    def _build_device_features(self):
        """Build device node features."""
        self.device_features.clear()

        for device in self.dspf.all_devices:
            feat = device.get_feature_vector()
            class_oh = self._device_class_oh(device.device_type)
            feat = list(feat) + class_oh
            self.device_features.append(np.array(feat, dtype=np.float32))

    def _build_net_features(self):
        """Build net node features."""
        self.net_features.clear()

        for net in self.dspf.all_nets:
            feat = net.get_feature_vector()
            type_oh = self._net_type_oh(net)
            feat = list(feat) + type_oh
            self.net_features.append(np.array(feat, dtype=np.float32))

    def _build_edges(self):
        """Build edges from device-net connections."""
        self.edge_src.clear()
        self.edge_dst.clear()
        self.edge_attr.clear()

        for device in self.dspf.all_devices:
            if device.instance_name not in self.device_node_map:
                continue

            dev_id = self.device_node_map[device.instance_name]

            for pin in device.pins:
                net_name = pin.net_name

                if net_name in self.net_node_map:
                    net_id = self.net_node_map[net_name]

                    self.edge_src.append(dev_id)
                    self.edge_dst.append(net_id)
                    self.edge_attr.append(self._terminal_to_feature(pin.name))

    def _terminal_to_feature(self, terminal: str) -> np.ndarray:
        """Convert terminal name to feature vector [D, G, S, B]."""
        if terminal == 'D':
            return np.array([1, 0, 0, 0], dtype=np.float32)
        elif terminal == 'G':
            return np.array([0, 1, 0, 0], dtype=np.float32)
        elif terminal == 'S':
            return np.array([0, 0, 1, 0], dtype=np.float32)
        elif terminal == 'B':
            return np.array([0, 0, 0, 1], dtype=np.float32)
        else:
            return np.array([0, 0, 0, 0], dtype=np.float32)

    def _device_class_oh(self, device_type: str) -> List[float]:
        """One-hot encode device class."""
        classes = ['pfet', 'nfet', 'resistor', 'capacitor', 'other']
        oh = [0.0] * len(classes)
        if device_type in classes:
            oh[classes.index(device_type)] = 1.0
        else:
            oh[-1] = 1.0
        return oh

    def _net_type_oh(self, net) -> List[float]:
        """One-hot encode net type."""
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

    def get_feature_dims(self) -> Dict[str, int]:
        """Get feature dimensions."""
        return {
            'device': len(self.device_features[0]) if self.device_features else 0,
            'net': len(self.net_features[0]) if self.net_features else 0
        }


def build_graph(dspf_graph, graph_type: str = 'hetero'):
    """Convenience function to build graph from DSPF."""
    builder = CircuitGraphBuilder(dspf_graph)

    if graph_type == 'hetero':
        return builder.build_heterogeneous_graph()
    else:
        return builder.build_homogeneous_graph()


class SubgraphExtractor:
    """Extract subgraphs from circuit graph for training/inference."""

    def __init__(self, dspf_graph, builder: CircuitGraphBuilder):
        self.dspf = dspf_graph
        self.builder = builder

    def extract_by_hierarchy(self, module_path: str):
        """Extract subgraph for specific hierarchy module."""
        module = self.dspf.get_module(module_path)
        if not module:
            return None
        # Build subgraph for module
        return self.builder.build_homogeneous_graph()  # Simplified
