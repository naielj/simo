"""Audit: matrix vs Gillespie substitution algorithm differential checks.

Both algorithms should produce the same distribution of substitutions.
These tests compare Hamming distance distributions using a two-sample t-test.
Passing means no large difference was detected at this sample size; it is not a
formal equivalence proof.
"""
import pytest
import numpy as np
from scipy.stats import ttest_ind

from simo.config import SimulationConfig
from simo.substitution import SubstitutionEvolver
from simo.models.jtt import JTTModel
from simo.models.jc import JCModel


N_REPLICATES = 2000


def _hamming_distances(model, algorithm, root, t, n_reps, seed):
    """Run n_reps substitution evolutions and return Hamming distances."""
    config = SimulationConfig(
        root_length=len(root),
        substitution_algorithm=algorithm,
    )
    rng = np.random.default_rng(seed=seed)
    evolver = SubstitutionEvolver(model, config, rng)

    distances = np.empty(n_reps, dtype=int)
    for i in range(n_reps):
        evolved = evolver.evolve_branch(root, t)
        distances[i] = sum(a != b for a, b in zip(root, evolved))
    return distances


# ---------------------------------------------------------------------------
# JTT: matrix vs gillespie
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestJTTAlgorithmEquivalence:
    """Screen JTT matrix vs Gillespie Hamming distance distributions."""

    @pytest.mark.parametrize("t", [0.1, 0.5, 1.0])
    def test_hamming_distribution_no_large_difference(self, t):
        """Two-sample t-test on Hamming distances, p > 0.01."""
        model = JTTModel()
        root = list(range(20)) * 5  # 100 sites, all 20 AAs represented

        d_matrix = _hamming_distances(
            model, "matrix", root, t, N_REPLICATES, seed=42)
        d_gillespie = _hamming_distances(
            model, "gillespie", root, t, N_REPLICATES, seed=43)

        stat, p_value = ttest_ind(d_matrix, d_gillespie)
        assert p_value > 0.01, (
            f"JTT t={t}: algorithms differ significantly, "
            f"t-stat={stat:.3f}, p={p_value:.6f}, "
            f"matrix_mean={d_matrix.mean():.2f}, "
            f"gillespie_mean={d_gillespie.mean():.2f}"
        )


# ---------------------------------------------------------------------------
# JC: matrix vs gillespie
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestJCAlgorithmEquivalence:
    """Screen JC matrix vs Gillespie Hamming distance distributions."""

    @pytest.mark.parametrize("t", [0.1, 0.5, 1.0])
    def test_hamming_distribution_no_large_difference(self, t):
        """Two-sample t-test on Hamming distances, p > 0.01."""
        model = JCModel()
        root = [0, 1, 2, 3] * 25  # 100 sites

        d_matrix = _hamming_distances(
            model, "matrix", root, t, N_REPLICATES, seed=42)
        d_gillespie = _hamming_distances(
            model, "gillespie", root, t, N_REPLICATES, seed=43)

        stat, p_value = ttest_ind(d_matrix, d_gillespie)
        assert p_value > 0.01, (
            f"JC t={t}: algorithms differ significantly, "
            f"t-stat={stat:.3f}, p={p_value:.6f}, "
            f"matrix_mean={d_matrix.mean():.2f}, "
            f"gillespie_mean={d_gillespie.mean():.2f}"
        )


# ---------------------------------------------------------------------------
# Mean Hamming distance cross-check against analytical expectation
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestExpectedHammingDistance:
    """Mean Hamming distance should match the analytical expectation
    from the transition probability matrix."""

    @pytest.mark.parametrize("t", [0.1, 0.5, 1.0])
    def test_jc_expected_hamming(self, t):
        """For JC with L sites, E[Hamming] = L * (1 - P_ii(t))."""
        model = JCModel()
        P = model.transition_probability(t)
        L = 100
        root = [0] * L

        # Analytical expected distance from state 0
        expected_distance = L * (1 - P[0, 0])

        d_matrix = _hamming_distances(
            model, "matrix", root, t, N_REPLICATES, seed=42)
        observed_mean = d_matrix.mean()

        # Tolerance: 4 sigma of the sampling distribution of the mean
        # Var[Hamming] <= L * p * (1-p) where p = 1 - P_ii
        p = 1 - P[0, 0]
        std_of_mean = np.sqrt(L * p * (1 - p) / N_REPLICATES)
        assert abs(observed_mean - expected_distance) < 4 * std_of_mean, (
            f"JC t={t}: observed mean {observed_mean:.2f} != "
            f"expected {expected_distance:.2f} "
            f"(4*sigma = {4*std_of_mean:.2f})"
        )
