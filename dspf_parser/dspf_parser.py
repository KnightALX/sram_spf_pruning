"""
DSPF Parser - IEEE 1484.14.3 Format
====================================

A robust DSPF (Detailed SIM) parser for post-simulation netlist pruning.

CRITICAL DESIGN NOTES:
- All devices are FLAT (no .SUBCKT/.ENDS nesting)
- Hierarchy is encoded in instance names via '.' separator
- Example: "TOP.DEC.M1" means M1 is inside DEC inside TOP
- Multi-finger devices appear as: "CELL.MMM5@1", "CELL.MMM5@2"
- Net names also encode hierarchy: "TOP.DEC.NET1"

Author: Claude Code
"""

import re
import sys
import gzip
import pickle
import argparse
import logging
import datetime
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Set, Any
from collections import defaultdict

# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logger(name: str = "DSPF", level: int = logging.INFO) -> logging.Logger:
    """Setup logger with timestamp and formatted output."""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


logger = setup_logger()


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class DevicePin:
    """Represents a device terminal connection."""
    name: str           # Pin name: D, G, S, B
    net_name: str       # Connected net (may include hierarchy prefix)
    pin_type: str = ""  # D/G/S/B terminal type


@dataclass
class DeviceParams:
    """MOS device parameters."""
    L: float = 0.0          # Gate length (m)
    W: float = 0.0          # Width (m)
    nfin: int = 1           # Number of fins
    nf: int = 1             # Number of fingers
    vt: str = 'normal'      # Threshold voltage
    # Extra parameters as dict
    extra: Dict[str, float] = field(default_factory=dict)

    def get_feature_vector(self) -> List[float]:
        """Convert params to feature vector."""
        vt_map = {'low': 0.0, 'normal': 1.0, 'high': 2.0, 'sramvt': 3.0, '': 1.0}
        return [
            float(self.nfin),
            float(self.nf),
            self.L * 1e9,   # nm
            self.W * 1e9,   # nm
            vt_map.get(self.vt, 1.0)
        ]


@dataclass
class Device:
    """
    Represents a circuit device (MOS).
    Instance names encode FULL hierarchy via '.' separator.
    Example: "TOP.DEC.MMM5@1" means MMM5 finger 1 inside DEC inside TOP
    """
    instance_name: str          # Full hierarchical name
    cell_name: str              # Base cell name (last part before @)
    device_type: str = 'mos'    # 'mos', 'resistor', 'capacitor', etc.

    # Pins: D, G, S, B
    pins: List[DevicePin] = field(default_factory=list)

    # Parameters
    params: Optional[DeviceParams] = None

    # Multi-finger index: MMM5@1 -> finger=1, MMM5@2 -> finger=2
    finger_index: Optional[int] = None

    # Aggregated finger group ID (for multi-finger devices)
    finger_group: Optional[str] = None  # e.g., "TOP.DEC.MMM5"

    # Node ID assigned during graph building
    node_id: Optional[int] = None

    def get_hierarchy(self) -> str:
        """Get hierarchy path (everything except last cell name)."""
        parts = self.instance_name.rsplit('.', 1)
        if len(parts) == 1:
            return ""
        return parts[0]

    def get_short_name(self) -> str:
        """Get short name without hierarchy."""
        return self.cell_name

    def get_feature_vector(self) -> List[float]:
        """
        Convert device to feature vector for GNN.
        Vector: [nfin, nf, L(nm), W(nm), vt, port_count]
        """
        if self.params:
            params_vec = self.params.get_feature_vector()
        else:
            params_vec = [1.0, 1.0, 0.0, 0.0, 1.0]

        return params_vec + [float(len(self.pins))]

    def get_device_class(self) -> str:
        """Get device class for classification."""
        if 'pfet' in self.cell_name.lower() or 'pch' in self.cell_name.lower():
            return 'pfet'
        elif 'nfet' in self.cell_name.lower() or 'nch' in self.cell_name.lower():
            return 'nfet'
        elif 'res' in self.cell_name.lower() or self.cell_name.upper().startswith('R'):
            return 'resistor'
        elif 'cap' in self.cell_name.lower() or self.cell_name.upper().startswith('C'):
            return 'capacitor'
        return 'mos'


@dataclass
class Net:
    """
    Represents a signal net.
    Net names also encode hierarchy via '.' separator.
    Example: "TOP.DEC.NET1" means NET1 inside DEC inside TOP
    """
    name: str                   # Full net name (may include hierarchy)
    short_name: str = ""        # Short name (last part after last '.')
    hierarchy_path: str = ""    # Hierarchy containing this net

    # Capacitance
    total_cap: float = 0.0      # Total capacitance from *|NET
    load_cap: float = 0.0       # Load capacitance

    # Parasitics
    resistors: List[Tuple[str, str, float]] = field(default_factory=list)  # (node1, node2, value)
    capacitors: List[Tuple[str, str, float]] = field(default_factory=list)

    # Connections: (device_instance, pin_name)
    connections: List[Tuple[str, str]] = field(default_factory=list)

    # Net attributes
    is_power: bool = False
    is_ground: bool = False
    is_input: bool = False
    is_output: bool = False
    is_inout: bool = False

    # Node ID
    node_id: Optional[int] = None

    def parse_hierarchy(self):
        """Parse hierarchy from net name."""
        parts = self.name.rsplit('.', 1)
        if len(parts) == 1:
            self.short_name = self.name
            self.hierarchy_path = ""
        else:
            self.hierarchy_path = parts[0]
            self.short_name = parts[1]

    def get_feature_vector(self) -> List[float]:
        """
        Convert net to feature vector.
        Vector: [total_cap(pF), load_cap(pF), num_res, num_cap, num_connections]
        """
        return [
            self.total_cap * 1e12,    # pF
            self.load_cap * 1e12,
            float(len(self.resistors)),
            float(len(self.capacitors)),
            float(len(self.connections))
        ]


@dataclass
class Module:
    """
    Represents a logical module extracted from hierarchy.
    Built by grouping devices by their hierarchy prefix.
    """
    path: str                    # Full path: "TOP.DEC"
    name: str                    # Short name: "DEC"
    level: int = 0               # Hierarchy depth

    devices: List[Device] = field(default_factory=list)
    nets: List[Net] = field(default_factory=list)

    parent: Optional['Module'] = None
    children: List['Module'] = field(default_factory=list)

    def add_device(self, device: Device):
        """Add device to module."""
        if device not in self.devices:
            self.devices.append(device)


class DSPFGraph:
    """
    Complete graph representation of a DSPF netlist.

    All devices are stored in a flat list.
    Modules are extracted by parsing hierarchy from instance names.
    """

    def __init__(self):
        self.design_name: str = ""
        self.source_file: str = ""

        # Flat device/net lists
        self.all_devices: List[Device] = []
        self.all_nets: List[Net] = []

        # Index maps
        self.device_map: Dict[str, Device] = {}      # instance_name -> Device
        self.net_map: Dict[str, Net] = {}            # net_name -> Net
        self.hierarchy_map: Dict[str, Module] = {}    # path -> Module

        # Finger groups: for aggregating multi-finger devices
        self.finger_groups: Dict[str, List[Device]] = defaultdict(list)

        # Statistics
        self.stats: Dict[str, Any] = {
            'lines_read': 0,
            'devices_found': 0,
            'nets_found': 0,
            'resistors_found': 0,
            'capacitors_found': 0,
            'finger_groups': 0
        }

    def build_hierarchy(self):
        """
        Build module hierarchy from flat device list.
        Groups devices by their hierarchy prefix.
        """
        module_devices: Dict[str, List[Device]] = defaultdict(list)

        for device in self.all_devices:
            hierarchy = device.get_hierarchy()
            module_devices[hierarchy].append(device)

        # Create modules
        for path, devices in module_devices.items():
            module = Module(
                path=path if path else "TOP",
                name=path.rsplit('.', 1)[-1] if path else "TOP",
                level=0 if not path else len(path.split('.'))
            )
            module.devices = devices

            # Add nets that belong to this module
            module_nets = set()
            for dev in devices:
                for pin in dev.pins:
                    net_name = self._get_net_full_name(pin.net_name)
                    if net_name in self.net_map:
                        module_nets.add(net_name)
            module.nets = [self.net_map[n] for n in module_nets]

            self.hierarchy_map[path if path else "TOP"] = module

        # Build parent-child relationships
        for path, module in self.hierarchy_map.items():
            parent_path = path.rsplit('.', 1)[0] if '.' in path else ""
            if parent_path and parent_path in self.hierarchy_map:
                module.parent = self.hierarchy_map[parent_path]
                module.parent.children.append(module)

        logger.info(f"[GRAPH] Built {len(self.hierarchy_map)} modules from {len(self.all_devices)} devices")

    def _get_net_full_name(self, net_name: str) -> str:
        """Get full net name, handling relative references."""
        # If net_name already has hierarchy, return as-is
        if '.' in net_name or '[' in net_name:
            return net_name
        # Try to resolve against current module context
        return net_name

    def get_module(self, path: str) -> Optional[Module]:
        """Get module by hierarchy path."""
        return self.hierarchy_map.get(path)

    def get_device(self, instance_name: str) -> Optional[Device]:
        """Get device by full instance name."""
        return self.device_map.get(instance_name)

    def get_net(self, net_name: str) -> Optional[Net]:
        """Get net by name."""
        return self.net_map.get(net_name)

    def aggregate_finger_devices(self):
        """
        Aggregate multi-finger devices into single device entries.
        MMM5@1, MMM5@2 -> MMM5 (with nf=2)
        """
        finger_groups: Dict[str, List[Device]] = defaultdict(list)

        for device in self.all_devices:
            if device.finger_index is not None:
                # This is a finger device, group it
                group_key = device.finger_group
                finger_groups[group_key].append(device)

        # Create aggregated devices
        aggregated = []
        seen_groups = set()

        for device in self.all_devices:
            if device.finger_index is not None:
                group_key = device.finger_group
                if group_key in seen_groups:
                    continue

                # Get all fingers
                fingers = sorted(finger_groups[group_key], key=lambda x: x.finger_index or 0)

                # Create aggregated device
                agg = Device(
                    instance_name=group_key,  # e.g., "TOP.DEC.MMM5"
                    cell_name=device.cell_name,
                    device_type=device.device_type,
                    params=device.params,
                    finger_index=None,
                    finger_group=group_key
                )
                agg.params = device.params
                if agg.params:
                    agg.params.nf = len(fingers)
                    agg.params.nfin = len(fingers)

                # Aggregate pins (use first finger's pins as template)
                agg.pins = [DevicePin(
                    name=p.name,
                    net_name=p.net_name,
                    pin_type=p.pin_type
                ) for p in fingers[0].pins]

                aggregated.append(agg)
                seen_groups.add(group_key)
                self.stats['finger_groups'] += 1
            else:
                # Regular device, keep as-is
                aggregated.append(device)

        self.all_devices = aggregated
        logger.info(f"[GRAPH] Aggregated {len(finger_groups)} finger groups")

    def summary(self) -> str:
        """Return summary string."""
        lines = [
            f"Design: {self.design_name}",
            f"Source: {self.source_file}",
            f"Devices: {len(self.all_devices)}",
            f"Nets: {len(self.all_nets)}",
            f"Modules: {len(self.hierarchy_map)}",
            f"Finger groups: {self.stats.get('finger_groups', 0)}",
        ]
        return "\n".join(lines)


# ============================================================================
# PARSER
# ============================================================================

class DSPFParser:
    """
    DSPF Parser - IEEE 1484.14.3 Format.

    KEY DESIGN:
    - All devices are FLAT (no nesting)
    - Hierarchy encoded in instance names via '.'
    - Example: "TOP.DEC.M1" = M1 inside DEC inside TOP
    - Multi-finger: "TOP.MMM5@1", "TOP.MMM5@2"
    - Net names also use hierarchy: "TOP.DEC.NET1"
    """

    def __init__(self, filepath: str):
        self.filepath = Path(filepath)
        self.lines: List[str] = []
        self.line_idx: int = 0

        # Graph being built
        self.graph = DSPFGraph()

        # Section tracking
        self.current_section = ""

    def parse(self) -> DSPFGraph:
        """Main parsing entry point."""
        logger.info(f"[PARSE] Starting DSPF parse: {self.filepath}")

        # Read file
        self._read_file()

        # Merge continuation lines
        self._merge_continuations()

        # Reset state
        self.graph = DSPFGraph()
        self.graph.source_file = str(self.filepath)

        # Parse
        self._parse_all_lines()

        # Post-process
        self._build_net_connections()
        self.graph.aggregate_finger_devices()
        self.graph.build_hierarchy()

        logger.info(f"[PARSE] Complete: {len(self.graph.all_devices)} devices, {len(self.graph.all_nets)} nets")

        return self.graph

    def _read_file(self):
        """Read DSPF file, handling .gz compression."""
        filepath = self.filepath

        if filepath.suffix == '.gz':
            logger.info("[PARSE] Reading gzipped file")
            with gzip.open(filepath, 'rt', encoding='utf-8', errors='ignore') as f:
                self.lines = f.readlines()
        else:
            logger.info("[PARSE] Reading text file")
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                self.lines = f.readlines()

        self.graph.stats['lines_read'] = len(self.lines)

    def _merge_continuations(self):
        """Merge lines ending with '+' continuation marker."""
        merged = []
        buffer = ""

        for line in self.lines:
            stripped = line.rstrip('\n\r')

            if stripped.endswith('+'):
                buffer += stripped[:-1] + " "
            else:
                buffer += stripped
                merged.append(buffer)
                buffer = ""

        if buffer:
            merged.append(buffer)

        self.lines = merged
        logger.debug(f"[PARSE] Merged: {len(self.lines)} lines")

    def _parse_all_lines(self):
        """Parse all lines, routing to appropriate handler."""
        self.line_idx = 0
        current_net = None

        while self.line_idx < len(self.lines):
            line = self.lines[self.line_idx].strip()

            if not line or line.startswith('*') or line.startswith('#'):
                self.line_idx += 1
                continue

            # Section headers (*|xxx)
            if line.startswith('*|'):
                section_type = line.split()[0] if line.split() else ""

                if section_type == '*|I':
                    # Instance section
                    self.current_section = '*|I'
                    self.line_idx = self._parse_instance_section()
                elif section_type == '*|NET':
                    # Net capacitance
                    current_net = self._parse_net_annotation()
                elif section_type == '*|P':
                    self.line_idx = self._parse_pin_section()
                elif section_type == '*|R':
                    self.line_idx = self._parse_rc_section('R')
                elif section_type == '*|C':
                    self.line_idx = self._parse_rc_section('C')
                else:
                    self.line_idx += 1
                continue

            # .HEADER
            if line.lower().startswith('.header'):
                self._parse_header(line)
                self.line_idx += 1
                continue

            # .NET END - end of netlist
            if re.match(r'^\.net\s*end', line, re.IGNORECASE):
                break

            # RC line (without section header) - may follow *|NET
            if current_net and self._is_rc_line(line):
                self.line_idx = self._parse_rc_following_net(line, current_net)
                continue

            # Regular device line (outside *|I section)
            if self._is_device_line(line) and not line.startswith('*|'):
                self._parse_device_line(line)
                self.line_idx += 1
                continue

            self.line_idx += 1

    def _parse_header(self, line: str):
        """Parse .HEADER section."""
        match = re.search(r'\.header\s+(\S+)', line, re.IGNORECASE)
        if match:
            self.graph.design_name = match.group(1)

    def _parse_instance_section(self) -> int:
        """
        Parse *|I (instance) section.
        All device instances appear here, FLAT (no nesting).
        """
        logger.debug("[PARSE] Parsing *|I section")

        while self.line_idx < len(self.lines):
            line = self.lines[self.line_idx].strip()

            # Check for section change
            if line.startswith('*|') and not line.startswith('*|I'):
                break

            # Skip *|I header
            if line.startswith('*|I'):
                self.line_idx += 1
                continue

            # Skip empty or comment
            if not line or line.startswith('*') or line.startswith('#'):
                self.line_idx += 1
                continue

            # Device line
            if self._is_device_line(line):
                self._parse_device_line(line)

            self.line_idx += 1

        return self.line_idx

    def _parse_device_line(self, line: str) -> Optional[Device]:
        """
        Parse a device instance line.

        Format: instance D G S B model L= W= nfin= ...

        Example:
        XXXINLATCH.XXDIN<0>.XXDLAT_WRONE.MMM5  XXXINLATCH.XXDIN<0>.XXDLAT_WRONE.MMM5:D  XXXINLATCH.XXDIN<0>.XXDLAT_WRONE.MMM5:G  VDDP  VDDP  plvt075_ckt L=9e-09 W=3.8e-08 nfin=2

        Hierarchy encoded in instance name:
        - XXXINLATCH.XXDIN<0>.XXDLAT_WRONE.MMM5
        - hierarchy = XXXINLATCH.XXDIN<0>.XXDLAT_WRONE
        - cell_name = MMM5
        """
        parts = line.split()

        if len(parts) < 6:
            return None

        instance_name = parts[0]
        d_net = parts[1]
        g_net = parts[2]
        s_net = parts[3]
        b_net = parts[4]
        model = parts[5]

        # Parse hierarchy and cell name from instance_name
        hierarchy, cell_name, finger_idx = self._parse_instance_name(instance_name)

        # Parse parameters
        params = self._parse_params(parts[6:] if len(parts) > 6 else [])

        # Create device
        device = Device(
            instance_name=instance_name,
            cell_name=cell_name,
            device_type=self._get_device_type(model),
            params=params,
            finger_index=finger_idx,
            finger_group=f"{hierarchy}.{cell_name}" if hierarchy else cell_name
        )

        # Create pins
        device.pins = [
            DevicePin(name='D', net_name=d_net, pin_type='D'),
            DevicePin(name='G', net_name=g_net, pin_type='G'),
            DevicePin(name='S', net_name=s_net, pin_type='S'),
            DevicePin(name='B', net_name=b_net, pin_type='B'),
        ]

        # Add to graph
        self._add_device(device)

        return device

    def _parse_instance_name(self, instance_name: str) -> Tuple[str, str, Optional[int]]:
        """
        Parse hierarchical instance name.

        Example: "TOP.DEC.MMM5@2"
        - hierarchy = "TOP.DEC"
        - cell_name = "MMM5"
        - finger_index = 2

        Example: "TOP.M1"
        - hierarchy = "TOP"
        - cell_name = "M1"
        - finger_index = None
        """
        # Split off finger index first
        finger_idx = None
        if '@' in instance_name:
            name_parts = instance_name.rsplit('@', 1)
            instance_name = name_parts[0]
            try:
                finger_idx = int(name_parts[1])
            except ValueError:
                finger_idx = None

        # Split hierarchy
        parts = instance_name.rsplit('.', 1)
        if len(parts) == 1:
            return "", parts[0], finger_idx

        hierarchy = parts[0]
        cell_name = parts[1]

        return hierarchy, cell_name, finger_idx

    def _parse_params(self, param_strs: List[str]) -> DeviceParams:
        """Parse device parameters from key=value pairs."""
        params = DeviceParams()

        for param_str in param_strs:
            if '=' not in param_str:
                continue

            key, value_str = param_str.split('=', 1)
            key = key.upper()
            value = self._parse_value(value_str)

            if key == 'L':
                params.L = value
            elif key == 'W':
                params.W = value
            elif key in ('NFIN', 'NF'):
                params.nfin = int(value) if value > 0 else 1
                params.nf = params.nfin
            elif key in ('VT', 'VTH'):
                params.vt = str(value).lower()
            else:
                params.extra[key] = value

        return params

    def _parse_value(self, value_str: str) -> float:
        """Parse numeric value with engineering suffixes."""
        value_str = value_str.strip()

        suffixes = {
            'p': 1e-12, 'f': 1e-15, 'a': 1e-18,
            'n': 1e-9, 'u': 1e-6, 'm': 1e-3,
            'k': 1e3, 'meg': 1e6, 'g': 1e9
        }

        for suffix, multiplier in suffixes.items():
            if value_str.lower().endswith(suffix):
                try:
                    return float(value_str[:-len(suffix)]) * multiplier
                except ValueError:
                    return 0.0

        try:
            return float(value_str)
        except ValueError:
            return 0.0

    def _parse_net_annotation(self) -> Optional[str]:
        """Parse *|NET annotation and return net name."""
        line = self.lines[self.line_idx].strip()

        # *|NET net_name capacitance
        match = re.match(r'^\*\|NET\s+(\S+)\s+([\d.eE+-]+)', line)
        if match:
            net_name = match.group(1)
            cap_value = self._parse_value(match.group(2))

            # Create or update net
            net = self._get_or_create_net(net_name)
            net.total_cap = cap_value
            net.load_cap = cap_value
            self.graph.stats['nets_found'] += 1

            self.line_idx += 1
            return net_name

        self.line_idx += 1
        return None

    def _parse_rc_following_net(self, line: str, current_net: str) -> int:
        """Parse RC lines that follow *|NET annotation."""
        while self.line_idx < len(self.lines):
            line = self.lines[self.line_idx].strip()

            # Stop if we hit another section
            if line.startswith('*|') or line.startswith('.') or not line:
                break

            # Skip comments
            if line.startswith('*'):
                self.line_idx += 1
                continue

            # Capacitor: Cname node1 node2 value
            cap_match = re.match(r'^C(\S+)\s+(\S+)\s+(\S+)\s+([\d.eE+-]+)', line)
            if cap_match:
                node1 = cap_match.group(2)
                node2 = cap_match.group(3)
                value = self._parse_value(cap_match.group(4))

                net = self._get_or_create_net(current_net)
                net.capacitors.append((node1, node2, value))
                self.graph.stats['capacitors_found'] += 1

                self.line_idx += 1
                continue

            # Resistor: Rname node1 node2 value
            res_match = re.match(r'^R(\S+)\s+(\S+)\s+(\S+)\s+([\d.eE+-]+)', line)
            if res_match:
                node1 = res_match.group(2)
                node2 = res_match.group(3)
                value = self._parse_value(res_match.group(4))

                net = self._get_or_create_net(current_net)
                net.resistors.append((node1, node2, value))
                self.graph.stats['resistors_found'] += 1

                self.line_idx += 1
                continue

            # Coupled capacitor: Ccname net1:idx net2:idx value
            # Skip for now
            if line.startswith('Cc'):
                self.line_idx += 1
                continue

            self.line_idx += 1

        return self.line_idx

    def _parse_rc_section(self, rc_type: str) -> int:
        """Parse *|R or *|C section."""
        logger.debug(f"[PARSE] Parsing *|{rc_type} section")

        while self.line_idx < len(self.lines):
            line = self.lines[self.line_idx].strip()

            if not line.startswith(f'*{rc_type}|') and not self._is_rc_line(line):
                break

            if line.startswith(f'*{rc_type}|'):
                self.line_idx += 1
                continue

            # Rname node1 node2 value
            if rc_type == 'R':
                match = re.match(r'^R(\S+)\s+(\S+)\s+(\S+)\s+([\d.eE+-]+)', line)
                if match:
                    node1 = match.group(2)
                    node2 = match.group(3)
                    value = self._parse_value(match.group(4))

                    net = self._get_or_create_net(node1)
                    net.resistors.append((node1, node2, value))
                    self.graph.stats['resistors_found'] += 1

            # Cname node1 node2 value
            elif rc_type == 'C':
                match = re.match(r'^C(\S+)\s+(\S+)\s+(\S+)\s+([\d.eE+-]+)', line)
                if match:
                    node1 = match.group(2)
                    node2 = match.group(3)
                    value = self._parse_value(match.group(4))

                    net = self._get_or_create_net(node1)
                    net.capacitors.append((node1, node2, value))
                    self.graph.stats['capacitors_found'] += 1

            self.line_idx += 1

        return self.line_idx

    def _parse_pin_section(self) -> int:
        """Parse *|P section for external pins."""
        logger.debug("[PARSE] Parsing *|P section")

        while self.line_idx < len(self.lines):
            line = self.lines[self.line_idx].strip()

            if not line.startswith('*|P'):
                break

            # *|P pin_num net_name direction
            match = re.match(r'^\*\|P(\d+)\s+(\S+)\s+(\w+)', line)
            if match:
                pin_num = match.group(1)
                net_name = match.group(2)
                direction = match.group(3).lower()

                net = self._get_or_create_net(net_name)
                if 'power' in direction or 'vdd' in net_name.lower():
                    net.is_power = True
                elif 'gnd' in net_name.lower() or 'vss' in net_name.lower():
                    net.is_ground = True
                elif 'input' in direction:
                    net.is_input = True
                elif 'output' in direction:
                    net.is_output = True
                elif 'inout' in direction:
                    net.is_inout = True

            self.line_idx += 1

        return self.line_idx

    def _is_device_line(self, line: str) -> bool:
        """Check if line is a device instance."""
        if not line or line.startswith('*') or line.startswith('.') or line.startswith('#'):
            return False

        parts = line.split()
        if len(parts) < 6:
            return False

        # Device names typically start with M, X, R, C
        first_char = parts[0][0].upper() if parts[0] else ''

        # Check for MOS or subckt instances
        if first_char in ('M', 'X'):
            return True

        # Check if it has parameter-like content after model name
        try:
            rest = ' '.join(parts[5:])
            if any(p.startswith('L=') or p.startswith('W=') for p in parts[5:]):
                return True
        except:
            pass

        return first_char in ('M', 'X')

    def _is_rc_line(self, line: str) -> bool:
        """Check if line is an RC parasitic."""
        if not line or line.startswith('*') or line.startswith('.'):
            return False
        return line[0].upper() in ('R', 'C')

    def _get_device_type(self, model: str) -> str:
        """Infer device type from model name."""
        model_lower = model.lower()

        if any(x in model_lower for x in ['pfet', 'pmos', 'pch']):
            return 'pfet'
        elif any(x in model_lower for x in ['nfet', 'nmos', 'nch']):
            return 'nfet'
        elif 'res' in model_lower:
            return 'resistor'
        elif 'cap' in model_lower:
            return 'capacitor'

        return 'mos'

    def _add_device(self, device: Device):
        """Add device to graph."""
        self.graph.all_devices.append(device)
        self.graph.device_map[device.instance_name] = device
        self.graph.stats['devices_found'] += 1

    def _get_or_create_net(self, net_name: str) -> Net:
        """Get existing net or create new one."""
        if net_name in self.graph.net_map:
            return self.graph.net_map[net_name]

        net = Net(name=net_name)
        net.parse_hierarchy()

        self.graph.net_map[net_name] = net
        self.graph.all_nets.append(net)

        return net

    def _build_net_connections(self):
        """Build device-to-net connections."""
        for device in self.graph.all_devices:
            for pin in device.pins:
                net_name = pin.net_name
                net = self._get_or_create_net(net_name)
                net.connections.append((device.instance_name, pin.name))

                # Update net attributes based on connected nets
                if 'vdd' in net_name.lower() or 'VDD' in net_name:
                    net.is_power = True
                elif 'vss' in net_name.lower() or 'GND' in net_name:
                    net.is_ground = True


def parse_dspf(filepath: str) -> DSPFGraph:
    """
    Convenience function to parse DSPF file.

    Args:
        filepath: Path to .spf or .spf.gz file

    Returns:
        DSPFGraph object ready for GNN processing
    """
    parser = DSPFParser(filepath)
    return parser.parse()


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Main entry point for DSPF parser."""
    parser = argparse.ArgumentParser(
        description='DSPF Parser → GNN-ready Graph',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  parse    Parse DSPF to .pkl
  extract  Extract hierarchy subgraph + visualize
  stats    Show netlist statistics

Examples:
  python dspf_parser.py parse -i design.spf -o graph.pkl
  python dspf_parser.py extract -p graph.pkl -m TOP.MOD1 --viz
  python dspf_parser.py stats -p graph.pkl
        """
    )

    subparsers = parser.add_subparsers(dest='command', required=True)

    # Parse mode
    p_parse = subparsers.add_parser('parse', help='Parse DSPF to .pkl')
    p_parse.add_argument('-i', '--input', required=True, help='Input .spf or .spf.gz')
    p_parse.add_argument('-o', '--output', default='dspf_graph.pkl', help='Output pickle file')

    # Extract mode
    p_extract = subparsers.add_parser('extract', help='Extract hierarchy subgraph + visualize')
    p_extract.add_argument('-p', '--pkl', required=True, help='Path to dspf_graph.pkl')
    p_extract.add_argument('-m', '--module', required=True, help='Module path')
    p_extract.add_argument('--viz', action='store_true', help='Show matplotlib figure')
    p_extract.add_argument('--save-viz', help='Save figure to PNG')

    # Stats mode
    p_stats = subparsers.add_parser('stats', help='Show netlist statistics')
    p_stats.add_argument('-p', '--pkl', required=True, help='Path to dspf_graph.pkl')

    args = parser.parse_args()

    if args.command == 'parse':
        logger.info(f"[CMD] Parsing: {args.input}")
        logger.info(f"[CMD] Output: {args.output}")

        start = datetime.datetime.now()
        graph = parse_dspf(args.input)
        elapsed = (datetime.datetime.now() - start).total_seconds()

        logger.info(f"[CMD] Completed in {elapsed:.2f}s")
        logger.info(f"[CMD] Saving to {args.output}")

        with open(args.output, 'wb') as f:
            pickle.dump(graph, f)

        print("\n" + graph.summary())

    elif args.command == 'extract':
        logger.info(f"[CMD] Loading: {args.pkl}")

        with open(args.pkl, 'rb') as f:
            graph = pickle.load(f)

        logger.info(f"[CMD] Extracting: {args.module}")

        subgraph = extract_subgraph(graph, args.module)

        if not subgraph:
            logger.error(f"[CMD] Module not found: {args.module}")
            print(f"Available modules:")
            for path in sorted(graph.hierarchy_map.keys())[:20]:
                print(f"  {path}")
            sys.exit(1)

        # Visualize
        if args.viz or args.save_viz:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 1, figsize=(16, 12))
            visualize_subgraph(graph, subgraph, ax)
            plt.title(f"Module: {args.module}\n{len(subgraph['devices'])} devices, {len(subgraph['nets'])} nets")
            plt.tight_layout()

            if args.save_viz:
                plt.savefig(args.save_viz, dpi=150, bbox_inches='tight')
                logger.info(f"[CMD] Saved: {args.save_viz}")

            if args.viz:
                plt.show()

        print(f"\nModule: {args.module}")
        print(f"Devices: {len(subgraph['devices'])}")
        print(f"Nets: {len(subgraph['nets'])}")
        print(f"Connections: {len(subgraph['connections'])}")

    elif args.command == 'stats':
        logger.info(f"[CMD] Loading: {args.pkl}")

        with open(args.pkl, 'rb') as f:
            graph = pickle.load(f)

        print("\n" + graph.summary())

        print("\nDevice types:")
        type_counts = defaultdict(int)
        for dev in graph.all_devices:
            type_counts[dev.device_type] += 1
        for dtype, count in sorted(type_counts.items()):
            print(f"  {dtype}: {count}")

        print(f"\nHierarchy modules ({len(graph.hierarchy_map)}):")
        for path in sorted(graph.hierarchy_map.keys())[:20]:
            mod = graph.hierarchy_map[path]
            print(f"  Level {mod.level}: {mod.path} ({len(mod.devices)} devices)")


def extract_subgraph(graph: DSPFGraph, module_path: str) -> Optional[Dict]:
    """
    Extract subgraph for a specific module hierarchy.

    Returns devices and nets belonging to the specified module.
    """
    module = graph.get_module(module_path)
    if not module:
        return None

    connections = []
    for device in module.devices:
        for pin in device.pins:
            connections.append({
                'device': device.instance_name,
                'cell': device.cell_name,
                'pin': pin.name,
                'net': pin.net_name
            })

    return {
        'module_path': module_path,
        'devices': module.devices,
        'nets': module.nets,
        'connections': connections
    }


def visualize_subgraph(graph: DSPFGraph, subgraph: Dict, ax):
    """
    Visualize subgraph with devices and nets.

    Layout: Hierarchical tree layout based on hierarchy.
    """
    import matplotlib.patches as mpatches

    ax.clear()

    devices = subgraph['devices']
    nets = subgraph['nets']

    if not devices:
        ax.text(0.5, 0.5, "No devices", ha='center', va='center')
        ax.axis('off')
        return

    # Build position map using hierarchy
    # Group devices by their parent module
    hierarchy_groups: Dict[str, List] = defaultdict(list)
    for dev in devices:
        h = dev.get_hierarchy()
        hierarchy_groups[h].append(dev)

    # Simple layered layout
    # X = hierarchy depth, Y = index within level
    pos: Dict[str, Tuple[float, float]] = {}

    all_hierarchies = sorted(set(d.get_hierarchy() for d in devices))
    level_height = {}
    for h in all_hierarchies:
        level = h.count('.') + (1 if h else 0)
        if level not in level_height:
            level_height[level] = 0
        level_height[level] += 1

    max_level = max(level_height.keys()) if level_height else 0
    level_counts = defaultdict(int)

    for dev in devices:
        h = dev.get_hierarchy()
        level = h.count('.') + (1 if h else 0)
        y = level_counts[level] * 2
        level_counts[level] += 1
        x = level * 4
        pos[dev.instance_name] = (x, y)

    # Nets on far right
    max_x = (max_level + 2) * 4
    for i, net in enumerate(nets):
        pos[f"net_{net.name}"] = (max_x, i * 2)

    # Draw connections
    for conn in subgraph['connections']:
        dev_name = conn['device']
        net_name = conn['net']

        if dev_name in pos and f"net_{net_name}" in pos:
            x0, y0 = pos[dev_name]
            x1, y1 = pos[f"net_{net_name}"]
            ax.plot([x0 + 1, x1 - 0.5], [y0, y1], 'k-', alpha=0.3, linewidth=0.5)

    # Draw devices as rectangles
    for dev in devices:
        if dev.instance_name in pos:
            x, y = pos[dev.instance_name]

            # Color by device type
            if 'pfet' in dev.device_type:
                color = '#FFB3B3'  # light red
            elif 'nfet' in dev.device_type:
                color = '#B3B3FF'  # light blue
            else:
                color = '#E0E0E0'

            rect = mpatches.FancyBboxPatch(
                (x - 0.5, y - 0.4), 1, 0.8,
                boxstyle="round,pad=0.05",
                facecolor=color,
                edgecolor='black',
                linewidth=1
            )
            ax.add_patch(rect)

            # Truncate name for display
            display_name = dev.cell_name[:12]
            ax.text(x, y, display_name, ha='center', va='center', fontsize=6)

    # Draw nets as circles
    net_colors = {
        'power': 'red',
        'ground': 'green',
        'input': 'orange',
        'output': 'purple',
        'inout': 'cyan',
        'signal': 'gray'
    }

    for net in nets:
        if f"net_{net.name}" in pos:
            x, y = pos[f"net_{net.name}"]

            if net.is_power:
                color = net_colors['power']
            elif net.is_ground:
                color = net_colors['ground']
            elif net.is_input:
                color = net_colors['input']
            elif net.is_output:
                color = net_colors['output']
            elif net.is_inout:
                color = net_colors['inout']
            else:
                color = net_colors['signal']

            circle = mpatches.Circle((x, y), 0.4, facecolor=color, edgecolor='black', linewidth=1)
            ax.add_patch(circle)
            ax.text(x, y, net.short_name[:8], ha='center', va='center', fontsize=5)

    # Configure axis
    ax.set_xlim(-2, max_x + 3)
    y_max = max(len(devices), len(nets)) * 2 + 2
    ax.set_ylim(-2, y_max)
    ax.set_aspect('equal')
    ax.axis('off')

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#FFB3B3', label='PFET'),
        mpatches.Patch(facecolor='#B3B3FF', label='NFET'),
        mpatches.Patch(facecolor='#E0E0E0', label='Other'),
        mpatches.Patch(facecolor='red', label='Power'),
        mpatches.Patch(facecolor='green', label='Ground'),
        mpatches.Patch(facecolor='orange', label='Input'),
        mpatches.Patch(facecolor='purple', label='Output'),
        mpatches.Patch(facecolor='gray', label='Signal'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8)


if __name__ == '__main__':
    main()
