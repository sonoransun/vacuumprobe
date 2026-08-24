"""
Exploratory studies: runnable, plotted, interpretable physics insights.

Each study writes output/studies/<name>.png and a JSON record of its
numbers. Run via the CLI:

    python -m vacuumprobe study --list
    python -m vacuumprobe study hypothesis
    python -m vacuumprobe study all [--tier 1] [--events N] [--seed S]

Tier 1 studies use one shared "base run" (replay engine, see runner.py);
tier 2 adds regeneration sweeps.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class StudySpec:
    module: str  # submodule within vacuumprobe.studies
    tier: int
    doc: str


STUDIES: dict[str, StudySpec] = {
    "hypothesis": StudySpec(
        "hypothesis", 1,
        "Aligned vs singlet vs uncorrelated vacuum pair spins vs STAR"),
    "bell": StudySpec(
        "bell", 1,
        "CHSH Bell test from decay daughters: quantum singlet vs "
        "classical ceilings, and the decoherence window"),
    "sensitivity": StudySpec(
        "sensitivity", 1,
        "Parameter scans + STAR-compatibility chi^2 contour"),
    "projection": StudySpec(
        "projection", 1,
        "Events needed for 3/5-sigma observation of P = 0.18"),
    "feeddown_anatomy": StudySpec(
        "feeddown_anatomy", 1,
        "How the Sigma0 1/3 depolarization propagates to <P>"),
    "centrality": StudySpec(
        "centrality", 1,
        "Multiplicity scan: why STAR used p+p, not Au+Au"),
    "decoherence_closure": StudySpec(
        "decoherence", 2,
        "Inject sigma_true, fit the Gaussian, test recovery"),
    "energy_scan": StudySpec(
        "energy_scan", 2,
        "pp yields and signal from 62.4 to 900 GeV"),
    "flavor_hierarchy": StudySpec(
        "flavor", 2,
        "Schwinger flavor hierarchy: bare vs constituent masses"),
    "vorticity": StudySpec(
        "vorticity", 2,
        "Global Lambda polarization from vorticity in Au+Au vs centrality"),
    "junction": StudySpec(
        "junction_study", 2,
        "Baryon-number transport: gluon junction vs valence quarks "
        "(net-B/net-Q ~ 2, the STAR Science 2026 signal)"),
}


def run_study(name: str, args) -> None:
    spec = STUDIES[name]
    mod = importlib.import_module(f".{spec.module}", __package__)
    print(f"── study: {name} (tier {spec.tier}) — {spec.doc}")
    mod.run(args)
