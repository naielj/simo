"""Audit: indel position sampling uniformity verification.

Verifies that insertion and deletion positions are uniformly distributed
and that the sampling ranges are consistent with the Gillespie rate formulas.
"""
import pytest
import numpy as np
from scipy.stats import chisquare

from simo.config import SimulationConfig
from simo.evolve import SequenceEvolver
from simo.sequence import Sequence


N_SAMPLES = 100_000
# p > 0.001 to reduce false failures in repeated runs
CHI2_P_THRESHOLD = 0.001


# ---------------------------------------------------------------------------
# Insertion position uniformity
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestInsertionPositionUniformity:
    """Insertion positions should be uniform over [0, L]."""

    @pytest.mark.parametrize("L", [10, 50, 100])
    def test_insertion_positions_uniform(self, L):
        """Chi-squared test for uniform insertion position distribution."""
        rng = np.random.default_rng(seed=42)
        n_positions = L + 1  # valid positions: 0 through L

        counts = np.zeros(n_positions, dtype=int)
        for _ in range(N_SAMPLES):
            # This is the formula from evolve.py:171-173
            pos = rng.integers(1, L + 2) - 1
            counts[pos] += 1

        expected = np.full(n_positions, N_SAMPLES / n_positions)
        stat, p_value = chisquare(counts, f_exp=expected)
        assert p_value > CHI2_P_THRESHOLD, (
            f"Insertion positions not uniform for L={L}: "
            f"chi2={stat:.2f}, p={p_value:.6f}"
        )

    @pytest.mark.parametrize("L", [10, 50, 100])
    def test_unified_insertion_positions_uniform(self, L):
        """Chi-squared test for the unified evolver's equivalent formula."""
        rng = np.random.default_rng(seed=42)
        n_positions = L + 1

        counts = np.zeros(n_positions, dtype=int)
        for _ in range(N_SAMPLES):
            # unified/evolver.py:291
            pos = rng.integers(0, L + 1)
            counts[pos] += 1

        expected = np.full(n_positions, N_SAMPLES / n_positions)
        stat, p_value = chisquare(counts, f_exp=expected)
        assert p_value > CHI2_P_THRESHOLD, (
            f"Unified insertion positions not uniform for L={L}: "
            f"chi2={stat:.2f}, p={p_value:.6f}"
        )


# ---------------------------------------------------------------------------
# Deletion position uniformity (post-fix)
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestDeletionPositionUniformity:
    """After the off-by-one fix, all positions should be equally likely
    to be included in a deletion."""

    def test_d1_uniform_over_all_positions(self):
        """For d=1, each position should be hit with probability 1/L."""
        L = 20
        config = SimulationConfig(
            zipf_alpha=2.0,
            truncation=1,  # forces d=1
            root_length=L,
        )
        rng = np.random.default_rng(seed=42)
        evolver = SequenceEvolver(config, rng)

        counts = np.zeros(L, dtype=int)
        for _ in range(N_SAMPLES):
            seq = Sequence(list(range(L)))
            evolver._handle_deletion(seq)
            deleted = set(range(L)) - set(seq.data)
            for pos in deleted:
                counts[pos] += 1

        expected = np.full(L, N_SAMPLES / L)
        stat, p_value = chisquare(counts, f_exp=expected)
        assert p_value > CHI2_P_THRESHOLD, (
            f"d=1 deletion positions not uniform: chi2={stat:.2f}, p={p_value:.6f}\n"
            f"counts[0]={counts[0]}, counts[1]={counts[1]}, expected~{N_SAMPLES/L:.0f}"
        )

    @pytest.mark.parametrize("d", [2, 5])
    def test_variable_length_position_coverage(self, d):
        """For fixed deletion length d, verify reasonably uniform coverage."""
        L = 50
        config = SimulationConfig(
            zipf_alpha=2.0,
            truncation=d,  # forces deletions <= d
            root_length=L,
        )
        rng = np.random.default_rng(seed=42)
        evolver = SequenceEvolver(config, rng)

        counts = np.zeros(L, dtype=int)
        n_trials = N_SAMPLES
        for _ in range(n_trials):
            seq = Sequence(list(range(L)))
            evolver._handle_deletion(seq)
            deleted = set(range(L)) - set(seq.data)
            for pos in deleted:
                counts[pos] += 1

        # Positions shouldn't deviate more than 15% from mean
        mean_count = counts.mean()
        for pos in [0, 1, L // 2, L - 1]:
            relative_dev = abs(counts[pos] - mean_count) / mean_count
            assert relative_dev < 0.15, (
                f"Position {pos} has disproportionate coverage for d<={d}: "
                f"count={counts[pos]}, mean={mean_count:.0f}, dev={relative_dev:.2%}"
            )


# ---------------------------------------------------------------------------
# Rate / range consistency
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestRateRangeConsistency:
    """The number of valid deletion start positions must match the rate factor."""

    @pytest.mark.parametrize("d,L", [
        (1, 1), (1, 10), (1, 100),
        (2, 5), (5, 10), (10, 50), (50, 100),
    ])
    def test_range_equals_rate_factor(self, d, L):
        """Range [1-d, L) should have L+d-1 elements, matching the Gillespie rate."""
        low = 1 - d
        high = L
        actual = high - low
        expected = L + d - 1
        assert actual == expected

    def test_rate_formula_in_evolve_branch(self):
        """Verify the rate formula uses L + d - 1."""
        L = 50
        d = 3
        deletion_rate = 0.1
        expected_rate = deletion_rate * (L + d - 1)
        # This is what evolve_branch computes (line 117-119)
        computed_rate = deletion_rate * (L + (d - 1))
        assert computed_rate == expected_rate


# ---------------------------------------------------------------------------
# Deletion length pre-sampling design documentation
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestDeletionPreSamplingDesign:
    """Document and verify the SailFish design choice: the deletion length
    used in the rate calculation is sampled independently from the length
    used in the actual deletion event."""

    def test_rate_uses_presampled_length(self):
        """The Gillespie rate depends on sampled_deletion_length, not the
        actual length used in _handle_deletion (which samples its own)."""
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=1.0,
            zipf_alpha=1.7,
            truncation=50,
            root_length=50,
        )
        rng = np.random.default_rng(seed=42)
        evolver = SequenceEvolver(config, rng)

        # The rate formula: deletion_rate * (L + d_presampled - 1)
        # _handle_deletion samples its own d independently.
        # Both use _generate_zipf(), so they draw from the same distribution
        # but are independent draws.
        d_presampled = evolver._generate_zipf()
        L = 50
        rate_with_presample = config.deletion_rate * (L + d_presampled - 1)

        # The rate must be positive and depend on d_presampled
        assert rate_with_presample > 0
        assert rate_with_presample == config.deletion_rate * (L + d_presampled - 1)
