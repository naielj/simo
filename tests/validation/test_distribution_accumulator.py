"""Tests for DistributionAccumulator and _compute_quantiles from the indel harness."""
from __future__ import annotations

import importlib
import importlib.util
import math
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Import helpers from the validation harness (not a package -- use importlib)
# ---------------------------------------------------------------------------
_VALIDATION_DIR = Path(__file__).resolve().parent.parent.parent / "validation"
_PROJECT_SRC = Path(__file__).resolve().parent.parent.parent / "src"

# Ensure simo is importable (the harness imports simo at module level)
if str(_PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(_PROJECT_SRC))

_spec = importlib.util.spec_from_file_location(
    "indel_validation", _VALIDATION_DIR / "indel_validation.py",
)
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

_compute_quantiles = _mod._compute_quantiles
DistributionAccumulator = _mod.DistributionAccumulator
WelfordAccumulator = _mod.WelfordAccumulator
extract_post_removal_metrics = _mod.extract_post_removal_metrics


# ===================================================================== #
#  _compute_quantiles                                                    #
# ===================================================================== #


class TestComputeQuantiles:
    """Tests for the pure-Python quantile helper."""

    def test_empty_returns_nan(self) -> None:
        result = _compute_quantiles([])
        assert all(math.isnan(v) for v in result.values())
        assert set(result.keys()) == {"p5", "p25", "p50", "p75", "p95"}

    def test_single_value(self) -> None:
        result = _compute_quantiles([42.0])
        for v in result.values():
            assert v == 42.0

    def test_known_values(self) -> None:
        """Linear interpolation on [0, 25, 50, 75, 100]."""
        values = [0.0, 25.0, 50.0, 75.0, 100.0]
        result = _compute_quantiles(values)
        assert result["p5"] == pytest.approx(5.0, abs=1e-10)
        assert result["p25"] == pytest.approx(25.0, abs=1e-10)
        assert result["p50"] == pytest.approx(50.0, abs=1e-10)
        assert result["p75"] == pytest.approx(75.0, abs=1e-10)
        assert result["p95"] == pytest.approx(95.0, abs=1e-10)

    def test_two_values(self) -> None:
        """Median of [0, 100] should be 50."""
        result = _compute_quantiles([0.0, 100.0])
        assert result["p50"] == pytest.approx(50.0, abs=1e-10)


# ===================================================================== #
#  DistributionAccumulator                                               #
# ===================================================================== #


class TestDistributionAccumulator:
    """Tests for the distributional accumulator wrapper."""

    def test_backward_compat_with_welford(self) -> None:
        """DistributionAccumulator produces identical mean/std/min/max/n."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 0.5]

        welford = WelfordAccumulator()
        dist = DistributionAccumulator()
        for v in values:
            welford.update(v)
            dist.update(v)

        w_result = welford.finalize()
        d_result = dist.finalize()

        for key in ("mean", "std", "min", "max", "n"):
            assert d_result[key] == pytest.approx(w_result[key], abs=1e-12), (
                f"Mismatch on {key}: {d_result[key]} vs {w_result[key]}"
            )

    def test_has_quantiles(self) -> None:
        """finalize() includes a quantiles sub-dict."""
        dist = DistributionAccumulator()
        for v in range(100):
            dist.update(float(v))
        result = dist.finalize()

        assert "quantiles" in result
        q = result["quantiles"]
        assert set(q.keys()) == {"p5", "p25", "p50", "p75", "p95"}
        # Median of 0..99 should be near 49.5
        assert q["p50"] == pytest.approx(49.5, abs=0.01)

    def test_empty_accumulator(self) -> None:
        """Empty DistributionAccumulator produces NaN values."""
        dist = DistributionAccumulator()
        result = dist.finalize()
        assert math.isnan(result["mean"])
        assert result["n"] == 0
        assert all(math.isnan(v) for v in result["quantiles"].values())

    def test_properties(self) -> None:
        """mean and n properties delegate correctly."""
        dist = DistributionAccumulator()
        dist.update(10.0)
        dist.update(20.0)
        assert dist.n == 2
        assert dist.mean == pytest.approx(15.0)


# ===================================================================== #
#  extract_post_removal_metrics -- leaf-level lists                      #
# ===================================================================== #


class TestExtractPostRemovalLeafLists:
    """Verify that leaf-level lists are exposed correctly."""

    def test_exposes_leaf_lists_with_correct_length(self) -> None:
        """New keys present and have one entry per leaf."""
        # Build a minimal mock MSA with 3 leaves
        msa = MagicMock()
        msa.alignments = {
            "A": list("ACGT--"),
            "B": list("A--G-T"),
            "C": list("ACGT-T"),
        }
        result = extract_post_removal_metrics(msa, 4)

        assert "leaf_gap_fractions" in result
        assert "leaf_ungapped_lengths" in result
        assert "leaf_gap_block_counts" in result
        assert len(result["leaf_gap_fractions"]) == 3
        assert len(result["leaf_ungapped_lengths"]) == 3
        assert len(result["leaf_gap_block_counts"]) == 3

    def test_none_msa_returns_empty_lists(self) -> None:
        result = extract_post_removal_metrics(None, 4)
        assert result["leaf_gap_fractions"] == []
        assert result["leaf_ungapped_lengths"] == []
        assert result["leaf_gap_block_counts"] == []

    def test_empty_alignments_returns_empty_lists(self) -> None:
        msa = MagicMock()
        msa.alignments = {}
        result = extract_post_removal_metrics(msa, 4)
        assert result["leaf_gap_fractions"] == []
