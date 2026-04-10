#!/usr/bin/env python3
"""
Top-level script to run the full vacuumprobe analysis.

Generates events for all three collision types and produces
comparison plots, demonstrating the relative impact of different
collision mechanisms on virtual quark-antiquark pair liberation
from the QCD vacuum.
"""

import sys
import time
from pathlib import Path

import numpy as np

from vacuumprobe.config import (
    SimulationConfig, CollisionType, HeavyIonParams, SpinParams,
)
from vacuumprobe.collisions import CollisionSimulator
from vacuumprobe.analysis import SpinCorrelationAnalyzer
from vacuumprobe.spin import expected_correlation_su6, expected_correlation_burkardt_jaffe
from vacuumprobe import visualization as vis


def main():
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)

    seed = 42
    n_events = 50000  # More events for better statistics

    print("=" * 70)
    print("  VACUUM PROBE: Virtual quark-antiquark pair liberation analysis")
    print("  Based on STAR Collaboration, Nature 650, 65-71 (2026)")
    print("=" * 70)

    # Theoretical predictions
    p_su6 = expected_correlation_su6()
    p_bj = expected_correlation_burkardt_jaffe()
    print(f"\n  Theoretical predictions for P_{{Lambda,Lambda-bar}}:")
    print(f"    SU(6) quark model:   {p_su6:.4f}")
    print(f"    Burkardt-Jaffe:      {p_bj:.4f}")
    print(f"    STAR measurement:    0.181 ± 0.035 (stat) ± 0.022 (sys)")

    # Define collision systems
    systems = {
        "pp_200": SimulationConfig(
            collision_type=CollisionType.PP,
            sqrt_s=200.0,
            n_events=n_events,
            random_seed=seed,
        ),
        "pp_510": SimulationConfig(
            collision_type=CollisionType.PP,
            sqrt_s=510.0,
            n_events=n_events,
            random_seed=seed + 1,
        ),
        "ee_91": SimulationConfig(
            collision_type=CollisionType.EE,
            sqrt_s=91.2,
            n_events=n_events,
            random_seed=seed + 2,
            spin=SpinParams(feeddown_fraction=0.70),
        ),
        "auau_200": SimulationConfig(
            collision_type=CollisionType.HEAVY_ION,
            sqrt_s=200.0,
            n_events=max(n_events // 20, 500),
            random_seed=seed + 3,
            heavy_ion=HeavyIonParams(
                global_polarization=0.01,
                n_coll_central=955,
            ),
        ),
    }

    results = {}
    for name, config in systems.items():
        print(f"\n{'─' * 60}")
        print(f"  System: {name} ({config.collision_type.value} at √s = {config.sqrt_s} GeV)")
        print(f"  Events: {config.n_events:,}")
        print(f"{'─' * 60}")

        t0 = time.time()
        simulator = CollisionSimulator(config)

        def progress(current, total, _t0=t0):
            elapsed = time.time() - _t0
            print(f"    Generating: {100*current/total:5.1f}% ({elapsed:.1f}s)", end="\r")

        events = simulator.generate_events(progress_callback=progress)
        t_gen = time.time() - t0
        print(f"\n    Generation complete: {t_gen:.1f}s")

        analyzer = SpinCorrelationAnalyzer(config)
        result = analyzer.analyze_events(events)
        results[name] = result
        t_total = time.time() - t0
        print(f"    Analysis complete:   {t_total - t_gen:.1f}s")

        print()
        print(analyzer.print_summary(result))

    # Generate all plots
    print(f"\n{'=' * 70}")
    print("  Generating plots...")
    print(f"{'=' * 70}")

    # Physics concept plots (independent of simulation data)
    vis.plot_schwinger_rates(output_path=output_dir / "schwinger_rates.png")
    print("  schwinger_rates.png")

    vis.plot_lund_fragmentation(output_path=output_dir / "lund_fragmentation.png")
    print("  lund_fragmentation.png")

    vis.plot_feeddown_diagram(output_path=output_dir / "feeddown_depolarization.png")
    print("  feeddown_depolarization.png")

    # Use pp_200 result for data-overlaid decoherence plot
    pp_result = results.get("pp_200")
    vis.plot_spin_decoherence_model(
        result=pp_result,
        output_path=output_dir / "decoherence_model.png",
    )
    print("  decoherence_model.png")

    # Per-system plots
    for name, result in results.items():
        vis.plot_angular_distribution(
            result, "LLbar",
            output_dir / f"{name}_angular_dist_LLbar.png",
        )
        print(f"  {name}_angular_dist_LLbar.png")

        vis.plot_correlation_vs_separation(
            result,
            output_dir / f"{name}_P_vs_deltaR.png",
        )
        print(f"  {name}_P_vs_deltaR.png")

        vis.plot_particle_kinematics(
            result,
            output_dir / f"{name}_kinematics.png",
        )
        print(f"  {name}_kinematics.png")

        vis.plot_signal_extraction(
            result,
            output_dir / f"{name}_signal_extraction.png",
        )
        print(f"  {name}_signal_extraction.png")

    # Cross-system comparison (pp, ee, heavy_ion)
    comparison_results = {}
    for name, result in results.items():
        key = result.collision_type
        if key not in comparison_results:
            comparison_results[key] = result

    vis.plot_collision_comparison(
        comparison_results,
        output_dir / "collision_comparison.png",
    )
    print("  collision_comparison.png")

    print(f"\n  All plots saved to {output_dir.resolve()}/")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
