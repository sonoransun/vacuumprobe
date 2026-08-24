"""
CLI entry point for vacuumprobe.

Usage:
    python -m vacuumprobe simulate --collision pp --energy 200 --events 10000
    python -m vacuumprobe simulate --collision ee --energy 91 --events 5000
    python -m vacuumprobe compare --events 5000
    python -m vacuumprobe schwinger
    python -m vacuumprobe study --list
    python -m vacuumprobe study all --tier 1
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path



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
    sim.add_argument(
        "--workers", "-w",
        type=int, default=None,
        help=(
            "Generate events in N parallel processes (default: serial; "
            "parallel results are deterministic given seed and workers "
            "but differ from serial single-stream results)"
        ),
    )
    sim.add_argument(
        "--json",
        type=str, default=None, metavar="PATH", dest="json_path",
        help="Write the analysis result to PATH as JSON",
    )
    sim.add_argument(
        "--junction",
        choices=["off", "junction", "quark"],
        default="off",
        help=(
            "Baryon-number transport to midrapidity (default: off, "
            "bit-identical to no transport): 'junction' stops the "
            "gluon junction with STAR's slope 0.64 and sea-democratic "
            "hadronization; 'quark' is the schematic valence-quark "
            "contrast (stopped B/Q = A/Z of the beam)"
        ),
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

    # --- study command ---
    study = subparsers.add_parser(
        "study",
        help="Run exploratory studies (see `study --list`)",
    )
    study.add_argument(
        "name", nargs="?", default="all",
        help="Study name, or 'all' (default)",
    )
    study.add_argument(
        "--list", action="store_true", dest="list_studies",
        help="List available studies and exit",
    )
    study.add_argument(
        "--tier", type=int, choices=[1, 2], default=None,
        help="With 'all': restrict to this tier",
    )
    study.add_argument(
        "--events", "-n", type=int, default=250000,
        help="Base-run events for replay studies (default: 250000)",
    )
    study.add_argument(
        "--seed", "-s", type=int, default=42,
        help="Random seed (default: 42)",
    )
    study.add_argument(
        "--output", "-o", type=str, default="output",
        help="Output directory (plots land in <output>/studies/)",
    )

    return parser


def run_simulate(args):
    from .config import SimulationConfig, CollisionType, JunctionParams
    from .collisions import CollisionSimulator
    from .analysis import SpinCorrelationAnalyzer

    ctype = CollisionType(args.collision)
    config = SimulationConfig(
        collision_type=ctype,
        sqrt_s=args.energy,
        n_events=args.events,
        random_seed=args.seed,
        junction=JunctionParams(mode=args.junction),
    )

    print(f"Generating {config.n_events:,} {ctype.value} events at √s = {config.sqrt_s} GeV...")
    t0 = time.time()

    simulator = CollisionSimulator(config)

    def progress(current, total):
        pct = 100 * current / total
        elapsed = time.time() - t0
        print(f"  {pct:5.1f}% ({current:,}/{total:,}) — {elapsed:.1f}s", end="\r")

    events = simulator.generate_events(progress_callback=progress,
                                       workers=args.workers)
    t_gen = time.time() - t0
    print(f"\n  Event generation: {t_gen:.1f}s")

    print("Analyzing spin correlations...")
    analyzer = SpinCorrelationAnalyzer(config)
    result = analyzer.analyze_events(events)
    t_ana = time.time() - t0 - t_gen
    print(f"  Analysis: {t_ana:.1f}s")

    print()
    print(analyzer.print_summary(result))

    if args.json_path:
        from .export import save_analysis_json
        save_analysis_json(result, args.json_path)
        print(f"\nAnalysis result written to {args.json_path}")

    if not args.no_plots:
        from . import visualization as vis
        output_dir = Path(args.output or "output")
        output_dir.mkdir(parents=True, exist_ok=True)

        prefix = f"{ctype.value}_{int(config.sqrt_s)}"

        print(f"\nSaving plots to {output_dir}/...")
        for ptype in ("LLbar", "LL", "LbarLbar"):
            vis.plot_angular_distribution(
                result, ptype,
                output_dir / f"{prefix}_angular_dist_{ptype}.png",
            )
        vis.plot_correlation_vs_separation(
            result,
            output_dir / f"{prefix}_P_vs_deltaR.png",
        )
        vis.plot_particle_kinematics(
            result,
            output_dir / f"{prefix}_kinematics.png",
        )
        vis.plot_signal_extraction(
            result,
            output_dir / f"{prefix}_signal_extraction.png",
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
            random_seed=args.seed + 1 if args.seed is not None else None,
        ),
        "heavy_ion": SimulationConfig(
            collision_type=CollisionType.HEAVY_ION,
            sqrt_s=200.0,
            n_events=max(args.events // 10, 100),  # Fewer events (each is larger)
            random_seed=args.seed + 2 if args.seed is not None else None,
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
            output_dir / f"{ctype}_angular_dist_LLbar.png",
        )

    print(f"Plots saved to {output_dir}/")


def run_schwinger(args=None):
    from . import visualization as vis
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)
    vis.plot_schwinger_rates(output_path=output_dir / "schwinger_rates.png")
    print("Schwinger rate plot saved to output/schwinger_rates.png")


def run_study(args):
    from .studies import STUDIES, run_study as _run

    if args.list_studies:
        for name, spec in STUDIES.items():
            print(f"  {name:20s} tier {spec.tier}  {spec.doc}")
        return

    args.output = Path(args.output)
    if args.name == "all":
        names = [n for n, s in STUDIES.items()
                 if args.tier is None or s.tier == args.tier]
    elif args.name in STUDIES:
        names = [args.name]
    else:
        print(f"Unknown study '{args.name}'. Available:")
        for name in STUDIES:
            print(f"  {name}")
        sys.exit(1)

    t0 = time.time()
    for name in names:
        _run(name, args)
    print(f"Completed {len(names)} studies in {time.time() - t0:.0f}s")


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
        args.workers = None
        args.json_path = None
        args.junction = "off"

    if args.command == "simulate":
        run_simulate(args)
    elif args.command == "compare":
        run_compare(args)
    elif args.command == "schwinger":
        run_schwinger(args)
    elif args.command == "study":
        run_study(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
