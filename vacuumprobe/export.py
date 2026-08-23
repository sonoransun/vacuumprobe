"""
JSON export of analysis results.

Converts an AnalysisResult into JSON-safe builtins (ndarrays to lists,
numpy scalars to Python scalars, tuples to lists) and writes it to disk.
"""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import numpy as np

from .analysis import AnalysisResult


def _json_safe(obj):
    """Recursively convert numpy containers/scalars to JSON-safe builtins."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {key: _json_safe(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(value) for value in obj]
    return obj


def analysis_result_to_dict(result: AnalysisResult) -> dict:
    """Convert an AnalysisResult to a JSON-serializable dict (field per key)."""
    return {f.name: _json_safe(getattr(result, f.name))
            for f in fields(result)}


def save_analysis_json(result: AnalysisResult, path: str | Path) -> None:
    """Write an AnalysisResult to `path` as JSON (parent dirs created)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(analysis_result_to_dict(result), f, indent=2)
