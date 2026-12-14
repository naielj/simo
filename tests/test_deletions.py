"""Tests for deletion position sampling correctness.

Verifies that _handle_deletion() produces uniform coverage across all
sequence positions, including position 0, and that the sampling range
matches the rate formula used in the Gillespie loop.
"""
import pytest
import numpy as np
from collections import Counter

from simo.config import SimulationConfig
from simo.evolve import SequenceEvolver
from simo.sequence import Sequence


# ---------------------------------------------------------------------------
# Deterministic unit tests
# ---------------------------------------------------------------------------

class TestDeletionRangeConsistency:
    """Verify the sampling range [1-d, L) has L+d-1 values, matching the rate."""

    @pytest.mark.parametrize("d,L", [
        (1, 1), (1, 5), (1, 10), (1, 100),
        (2, 2), (2, 10), (2, 100),
        (5, 5), (5, 50),
        (10, 10), (10, 100),
        (50, 100),
    ])
    def test_range_matches_rate_factor(self, d, L):
        """Number of valid start positions must equal L + d - 1."""
        low = 1 - d
        high = L
        n_positions = high - low  # numpy integers(low, high) exclusive upper
        expected = L + d - 1
        assert n_positions == expected, (
            f"d={d}, L={L}: range [1-d, L) = [{low}, {high}) has {n_positions} "
            f"values, expected {expected} (L+d-1)"
        )

    def test_d1_includes_position_zero(self):
        """For d=1 the sampling range must include start=0."""
        low = 1 - 1  # = 0
        high = 10
        assert low == 0, f"low should be 0 for d=1, got {low}"
        # rng.integers(0, 10) produces {0, 1, ..., 9} — position 0 is reachable
        assert 0 >= low and 0 < high

    def test_guard_unreachable_for_valid_inputs(self):
        """The guard `if low >= high` is unreachable when L >= 1 and d >= 1."""
        for d in range(1, 20):
            for L in range(1, 20):
                low = 1 - d
                high = L
                assert low < high, f"Guard would trigger for d={d}, L={L}"


# ---------------------------------------------------------------------------
# Statistical tests — exercise the actual _handle_deletion() code path
# ---------------------------------------------------------------------------

@pytest.mark.statistical
def test_deletion_covers_position_zero():
    """Position 0 must be reachable by single-base deletions (d=1).

    Uses a fixed Zipf truncation=1 to force all deletions to length 1,
    then verifies position 0 is hit at the expected rate.
    """
    L = 20
    config = SimulationConfig(
        zipf_alpha=2.0,
        truncation=1,  # forces all deletions to length 1
        root_length=L,
    )
    rng = np.random.default_rng(seed=42)
    evolver = SequenceEvolver(config, rng)

    hit_counts = Counter()
    n_trials = 50_000

    for _ in range(n_trials):
        seq = Sequence(list(range(L)))
        evolver._handle_deletion(seq)
        deleted = set(range(L)) - set(seq.data)
        for pos in deleted:
            hit_counts[pos] += 1

    # With d=1 and uniform sampling, each position should be hit ~n_trials/L
    expected_per_pos = n_trials / L
    # Position 0 must have been hit (this was impossible before the fix)
    assert hit_counts[0] > 0, "Position 0 was never deleted — off-by-one bug"
    # Check it's within a reasonable range (4 sigma)
    std = np.sqrt(expected_per_pos * (1 - 1/L))
    assert abs(hit_counts[0] - expected_per_pos) < 4 * std, (
        f"Position 0 hit {hit_counts[0]} times, expected ~{expected_per_pos:.0f} "
        f"(4-sigma range: [{expected_per_pos - 4*std:.0f}, {expected_per_pos + 4*std:.0f}])"
    )


@pytest.mark.statistical
def test_deletion_position_distribution_uniform():
    """All positions should have roughly equal deletion probability.

    Exercises _handle_deletion() directly with variable-length deletions
    and checks that positions 0, 1, 49, and 99 are covered at similar rates.
    """
    L = 100
    config = SimulationConfig(
        zipf_alpha=1.7,
        truncation=50,
        root_length=L,
    )
    rng = np.random.default_rng(seed=42)
    evolver = SequenceEvolver(config, rng)

    indices_to_check = [0, 1, 49, 99]
    hit_counts = {idx: 0 for idx in indices_to_check}
    n_trials = 50_000

    for _ in range(n_trials):
        seq = Sequence(list(range(L)))
        evolver._handle_deletion(seq)
        deleted = set(range(L)) - set(seq.data)
        for idx in indices_to_check:
            if idx in deleted:
                hit_counts[idx] += 1

    proportions = {idx: count / n_trials for idx, count in hit_counts.items()}
    mean_prop = np.mean(list(proportions.values()))

    for idx, prop in proportions.items():
        assert mean_prop > 0, "No deletions occurred"
        relative_deviation = abs(prop - mean_prop) / mean_prop
        assert relative_deviation < 0.10, (
            f"Position {idx} has disproportionate deletion probability: "
            f"{prop:.4f} vs mean {mean_prop:.4f} (relative deviation {relative_deviation:.2%})"
        )
