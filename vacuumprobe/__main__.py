"""
CLI entry point for vacuumprobe.

Usage:
    python -m vacuumprobe --collision pp --energy 200 --events 10000
    python -m vacuumprobe --collision ee --energy 91 --events 5000
    python -m vacuumprobe compare --events 5000
    python -m vacuumprobe schwinger
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vacuumprobe",
        description=(
            "Simulate quark-antiquark pair liberation from the QCD vacuum "
            "and measure spin correlations across collision types."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # --- simulate command ---
    sim = subparsers.add_parser("simulate", help="Run simulation and analysis")
    sim.add_argument(
        "--collision", "-c",
        choices=["pp", "heavy_ion", "ee"],
        default="pp",
        help="Collision type (default: pp)",
    )
    sim.add_argument(
        "--energy", "-e",
        type=float, default=200.0,
        help="Center-of-mass energy in GeV (default: 200)",
    )
    sim.add_argument(
        "--events", "-n",
        type=int, default=10000,
        help="Number of events to generate (default: 10000)",
    )
    sim.add_argument(
        "--seed", "-s",
        type=int, default=None,
        help="Random seed for reproducibility",
    )
    sim.add_argument(
        "--output", "-o",
        type=str, default=None,
        help="Output directory for plots (default: ./output)",
    )
    sim.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip plot generation",
    )

    # --- compare command ---
    comp = subparsers.add_parser(
        "compare",
        help="Compare spin correlations across all collision types",
    )
    comp.add_argument(
        "--events", "-n",
        type=int, default=10000,
        help="Events per collision type (default: 10000)",
    )
    comp.add_argument(
        "--seed", "-s",
        type=int, default=42,
        help="Random seed",
    )
    comp.add_argument(
        "--output", "-o",
        type=str, default=None,
        help="Output directory for plots",
    )

    # --- schwinger command ---
    subparsers.add_parser(
        "schwinger",
        help="Plot Schwinger mechanism pair production rates",
    )

    return parser


def run_simulate(args):
    from .config import SimulationConfig, CollisionType
    from .collisions import CollisionSimulator
    from .analysis import SpinCorrelationAnalyzer

    ctype = CollisionType(args.collision)
    config = SimulationConfig(
        collision_type=ctype,
        sqrt_s=args.energy,
        n_events=args.events,
        random_seed=args.seed,
    )

    print(f"Generating {config.n_events:,} {ctype.value} events at √s = {config.sqrt_s} GeV...")
    t0 = time.time()

    simulator = CollisionSimulator(config)

    def progress(current, total):
        pct = 100 * current / total
        elapsed = time.time() - t0
        print(f"  {pct:5.1f}% ({current:,}/{total:,}) — {elapsed:.1f}s", end="\r")

    events = simulator.generate_events(progress_callback=progress)
    t_gen = time.time() - t0
    print(f"\n  Event generation: {t_gen:.1f}s")

    print("Analyzing spin correlations...")
    analyzer = SpinCorrelationAnalyzer(config)
    result = analyzer.analyze_events(events)
    t_ana = time.time() - t0 - t_gen
    print(f"  Analysis: {t_ana:.1f}s")

    print()
    print(analyzer.print_summary(result))

    if not args.no_plots:
        from . import visualization as vis
        output_dir = Path(args.output or "output")
        output_dir.mkdir(parents=True, exist_ok=True)

        prefix = f"{ctype.value}_{int(config.sqrt_s)}"

        print(f"\nSaving plots to {output_dir}/...")
        vis.plot_angular_distribution(
            result, "LLbar",
            output_dir / f"{prefix}_angular_dist.png",
        )
        vis.plot_correlation_vs_separation(
            result,
            output_dir / f"{prefix}_P_vs_deltaR.png",
        )
        vis.plot_particle_kinematics(
            result,
            output_dir / f"{prefix}_kinematics.png",
        )
        print("  Done.")


def run_compare(args):
    from .config import SimulationConfig, CollisionType, HeavyIonParams
    from .collisions import CollisionSimulator
    from .analysis import SpinCorrelationAnalyzer
    from . import visualization as vis

    output_dir = Path(args.output or "output")
    output_dir.mkdir(parents=True, exist_ok=True)

    configs = {
        "pp": SimulationConfig(
            collision_type=CollisionType.PP,
            sqrt_s=200.0,
            n_events=args.events,
            random_seed=args.seed,
        ),
        "ee": SimulationConfig(
            collision_type=CollisionType.EE,
            sqrt_s=91.2,
            n_events=args.events,
            random_seed=args.seed + 1 if args.seed else None,
        ),
        "heavy_ion": SimulationConfig(
            collision_type=CollisionType.HEAVY_ION,
            sqrt_s=200.0,
            n_events=max(args.events // 10, 100),  # Fewer events (each is larger)
            random_seed=args.seed + 2 if args.seed else None,
            heavy_ion=HeavyIonParams(global_polarization=0.01),
        ),
    }

    results = {}
    for ctype, config in configs.items():
        print(f"\n--- {ctype} at √s = {config.sqrt_s} GeV ({config.n_events:,} events) ---")
        t0 = time.time()

        simulator = CollisionSimulator(config)
        events = simulator.generate_events()
        print(f"  Generated in {time.time() - t0:.1f}s")

        analyzer = SpinCorrelationAnalyzer(config)
        result = analyzer.analyze_events(events)
        results[ctype] = result

        print(analyzer.print_summary(result))

    print("\nGenerating comparison plots...")
    vis.plot_collision_comparison(results, output_dir / "collision_comparison.png")
    vis.plot_schwinger_rates(output_path=output_dir / "schwinger_rates.png")

    # Individual plots for each system
    for ctype, result in results.items():
        vis.plot_angular_distribution(
            result, "LLbar",
            output_dir / f"{ctype}_angular_dist.png",
        )

    print(f"Plots saved to {output_dir}/")


def run_schwinger(args=None):
    from . import visualization as vis
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)
    vis.plot_schwinger_rates(output_path=output_dir / "schwinger_rates.png")
    print("Schwinger rate plot saved to output/schwinger_rates.png")


def main():
    parser = make_parser()
    args = parser.parse_args()

    if args.command is None:
        # Default: run pp simulation
        args.command = "simulate"
        args.collision = "pp"
        args.energy = 200.0
        args.events = 10000
        args.seed = 42
        args.output = None
        args.no_plots = False

    if args.command == "simulate":
        run_simulate(args)
    elif args.command == "compare":
        run_compare(args)
    elif args.command == "schwinger":
        run_schwinger(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
