"""
SPF Post-Simulation Netlist Pruning Tool
=========================================

Main entry point for the netlist pruning pipeline.

Usage:
    python main.py --input design.spf --output design_pruned.spf

    # With GCN model
    python main.py --input design.spf --output design_pruned.spf --model gcn_model.pt

    # With timing correlation
    python main.py --input design.spf --output design_pruned.spf --delays delays.npz

Workflow:
    1. Parse SPF/DSPF netlist
    2. Convert to GNN graph representation
    3. Classify redundant subgraphs (GCN or rule-based)
    4. Cluster similar subgraphs
    5. Select representatives
    6. Generate pruned netlist
    7. Correlation analysis and calibration
    8. Evaluation report
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

# Package imports
from spf_parser import parse_spf, DSPFNetlist
from graph_builder import CircuitGraphBuilder, netlist_to_graph
from gnn_model import RedundancyGCN
from pruning_engine import PruningEngine, write_pruned_netlist
from calibration import CorrelationAnalyzer, DelayCalibrator
from evaluation import PruningEvaluator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description='SPF Post-Simulation Netlist Pruning Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic pruning (rule-based classification)
  python main.py --input design.spf --output design_pruned.spf

  # With pre-trained GCN model
  python main.py --input design.spf --output design_pruned.spf --model gcn_model.pt

  # With timing data for correlation
  python main.py --input design.spf --output design_pruned.spf --delays delays.npz

  # Full pipeline with all options
  python main.py --input design.spf --output design_pruned.spf \\
                 --model gcn_model.pt --delays delays.npz \\
                 --redundancy-threshold 0.6 --delay-threshold 0.02
        """
    )

    parser.add_argument('--input', '-i', required=True,
                       help='Input SPF/DSPF file')
    parser.add_argument('--output', '-o', required=True,
                       help='Output pruned SPF file')
    parser.add_argument('--model', '-m', default=None,
                       help='Pre-trained GCN model file (.pt)')
    parser.add_argument('--delays', '-d', default=None,
                       help='NPZ file with original and pruned delays')

    # Thresholds
    parser.add_argument('--redundancy-threshold', '-r', type=float, default=0.5,
                       help='Redundancy classification threshold (0-1, default: 0.5)')
    parser.add_argument('--delay-threshold', '-t', type=float, default=0.02,
                       help='Maximum allowed delay error as fraction (default: 0.02 = 2%%)')

    # Options
    parser.add_argument('--preserve-critical-paths', action='store_true', default=True,
                       help='Preserve critical timing paths (default: True)')
    parser.add_argument('--no-calibration', action='store_true',
                       help='Skip calibration step')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose output')

    return parser.parse_args()


def load_model(model_path: str, in_channels: int = 14) -> RedundancyGCN:
    """Load pre-trained GCN model."""
    logger.info(f"Loading model from {model_path}")
    model = RedundancyGCN(in_channels=in_channels)
    # model.load_state_dict(torch.load(model_path))
    # Note: Would need torch to actually load
    logger.info("Model loaded (placeholder)")
    return model


def load_delays(delays_path: str) -> tuple:
    """Load delay data from NPZ file."""
    logger.info(f"Loading delays from {delays_path}")
    data = np.load(delays_path)
    original_delays = data['original']
    pruned_delays = data['pruned']
    return original_delays, pruned_delays


def run_pipeline(args):
    """Execute the pruning pipeline."""
    logger.info("=" * 60)
    logger.info("SPF POST-SIMULATION NETLIST PRUNING")
    logger.info("=" * 60)

    # Step 1: Parse SPF
    logger.info(f"\n[1/7] Parsing SPF file: {args.input}")
    netlist = parse_spf(args.input)
    logger.info(f"      Found {netlist.total_devices} devices, {netlist.total_nets} nets")

    # Step 2: Build graph
    logger.info("\n[2/7] Building circuit graph")
    builder = CircuitGraphBuilder(netlist)
    graph = builder.build_bipartite_graph()
    logger.info(f"      Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    logger.info(f"      Subgraphs: {len(builder.subgraphs)}")

    # Step 3: Load model (optional)
    model = None
    if args.model and Path(args.model).exists():
        logger.info(f"\n[3/7] Loading GCN model: {args.model}")
        model = load_model(args.model)
    else:
        logger.info("\n[3/7] Using rule-based classification (no model)")

    # Step 4: Run pruning
    logger.info("\n[4/7] Running pruning engine")
    engine = PruningEngine(netlist, builder, model)
    result = engine.run_pruning(
        redundancy_threshold=args.redundancy_threshold,
        delay_threshold=args.delay_threshold,
        preserve_critical_paths=args.preserve_critical_paths
    )

    logger.info(f"      Original: {result.original_device_count} devices, {result.original_net_count} nets")
    logger.info(f"      Pruned:   {result.pruned_device_count} devices, {result.pruned_net_count} nets")
    logger.info(f"      Removed:  {len(result.removed_subgraphs)} subgraphs")

    # Step 5: Write pruned netlist
    logger.info(f"\n[5/7] Writing pruned netlist: {args.output}")
    pruned_subckt = engine.get_pruned_subckt(netlist.root)
    write_pruned_netlist(pruned_subckt, args.output)
    logger.info("      Done")

    # Step 6: Correlation analysis (if timing data)
    correlation_result = None
    if args.delays and Path(args.delays).exists():
        logger.info("\n[6/7] Running correlation analysis")
        original_delays, pruned_delays = load_delays(args.delays)

        analyzer = CorrelationAnalyzer(threshold=args.delay_threshold)
        analyzer.set_data(original_delays, pruned_delays)
        correlation_result = analyzer.compute_correlation()

        logger.info(f"      Pearson r: {correlation_result.pearson_r:.4f}")
        logger.info(f"      Spearman r: {correlation_result.spearman_r:.4f}")
        logger.info(f"      Within {args.delay_threshold*100}%: {correlation_result.within_threshold_pct:.1f}%")

        if not args.no_calibration:
            logger.info("\n      Applying calibration...")
            calibrated, model = analyzer.apply_calibration()
            logger.info(f"      Calibrated R²: {model.r_squared:.4f}")

    # Step 7: Generate report
    logger.info("\n[7/7] Evaluation Summary")
    logger.info("-" * 40)
    reduction = (result.original_device_count - result.pruned_device_count) / result.original_device_count * 100
    logger.info(f"Device reduction: {reduction:.2f}%")
    logger.info(f"Subgraphs removed: {len(result.removed_subgraphs)}")

    if correlation_result:
        if correlation_result.pearson_r > 0.95:
            logger.info("Correlation: EXCELLENT (>0.95)")
        elif correlation_result.pearson_r > 0.85:
            logger.info("Correlation: GOOD (0.85-0.95)")
        elif correlation_result.pearson_r > 0.70:
            logger.info("Correlation: MODERATE (0.70-0.85)")
        else:
            logger.info("Correlation: POOR (<0.70)")

    logger.info("\n" + "=" * 60)
    logger.info("PRUNING COMPLETE")
    logger.info("=" * 60)

    return result


def main():
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        run_pipeline(args)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
