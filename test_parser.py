#!/usr/bin/env python3
"""
Test script for DSPF Parser
"""

import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

from dspf_parser import parse_dspf

def test_parser():
    test_file = Path(__file__).parent / 'examples' / 'test_decoder.spf'

    print(f"[TEST] Parsing: {test_file}")
    print("=" * 60)

    graph = parse_dspf(str(test_file))

    print(f"\n[PARSED SUMMARY]")
    print(f"Design: {graph.design_name}")
    print(f"Devices: {len(graph.all_devices)}")
    print(f"Nets: {len(graph.all_nets)}")
    print(f"Modules: {len(graph.hierarchy_map)}")

    print(f"\n[DEVICE DETAILS]")
    for dev in graph.all_devices[:10]:
        print(f"  {dev.instance_name}")
        print(f"    cell={dev.cell_name}, type={dev.device_type}, finger={dev.finger_index}")
        if dev.params:
            print(f"    params: L={dev.params.L*1e9:.2f}n, W={dev.params.W*1e9:.2f}n, nfin={dev.params.nfin}")

    print(f"\n[MODULE HIERARCHY]")
    for path, mod in sorted(graph.hierarchy_map.items())[:10]:
        print(f"  Level {mod.level}: {mod.path} ({len(mod.devices)} devices)")

    print(f"\n[NET DETAILS]")
    for net in list(graph.all_nets)[:5]:
        print(f"  {net.name}: cap={net.total_cap*1e12:.3f}pF, {len(net.connections)} connections")

    print(f"\n[FINGER GROUPS]")
    groups = {}
    for dev in graph.all_devices:
        if dev.finger_group:
            if dev.finger_group not in groups:
                groups[dev.finger_group] = []
            groups[dev.finger_group].append(dev.finger_index)

    for group, fingers in sorted(groups.items()):
        print(f"  {group}: fingers={sorted(fingers)}")

    return graph


if __name__ == '__main__':
    test_parser()
