"""Smoke tests for the indel validation harness.

Exercises condition sweeps, coordinate invariants, and the tiny-tree
differential alignment check on minimal inputs.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Import helpers from the validation harness (not a package -- use importlib)
# ---------------------------------------------------------------------------
_VALIDATION_DIR = Path(__file__).resolve().parent.parent.parent / "validation"
_PROJECT_SRC = Path(__file__).resolve().parent.parent.parent / "src"

if str(_PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(_PROJECT_SRC))

_spec = importlib.util.spec_from_file_location(
    "indel_validation", _VALIDATION_DIR / "indel_validation.py",
)
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

main = _mod.main


@pytest.mark.slow
def test_indel_harness_smoke_subset() -> None:
    """Harness passes on a minimal condition subset (no differential)."""
    exit_code = main([
        "--tier", "smoke",
        "--regimes", "I0", "I2",
        "--trees", "T1",
        "--seed", "99",
        "--skip-ordering",
        "--skip-robustness",
        "--skip-differential",
    ])
    assert exit_code == 0


@pytest.mark.slow
def test_indel_harness_coordinate_and_differential() -> None:
    """Coordinate invariants and differential check pass on tiny inputs."""
    exit_code = main([
        "--tier", "smoke",
        "--regimes", "I2",
        "--trees", "T1",
        "--seed", "77",
        "--skip-ordering",
        "--skip-robustness",
    ])
    assert exit_code == 0
