"""Mathematical validation tests for protein substitution models.

Verifies that WAG and LG models satisfy the mathematical properties required
of any valid continuous-time Markov chain: detailed balance, stationarity,
semigroup, exchangeability, rate scaling, and convergence. Replaces the
per-model test_wag_validation.py and test_lg_validation.py files.
"""

import pytest
import numpy as np
from scipy.linalg import expm

from simo.models.lg import LGModel
from simo.models.wag import WAGModel

VALIDATION_MODELS = [
    pytest.param(WAGModel, id="wag"),
    pytest.param(LGModel, id="lg"),
]


class TestEquilibriumFrequencies:
    """Equilibrium frequency validity."""

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_sum_to_one(self, model_cls):
        freqs = model_cls().equilibrium_frequencies
        assert np.allclose(freqs.sum(), 1.0, atol=1e-10)

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_all_positive_and_less_than_one(self, model_cls):
        freqs = model_cls().equilibrium_frequencies
        assert np.all(freqs > 0)
        assert np.all(freqs < 1.0)


class TestRateMatrixProperties:
    """Rate matrix Q structural requirements."""

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_row_sums_zero(self, model_cls):
        Q = model_cls().rate_matrix
        assert np.allclose(Q.sum(axis=1), 0.0, atol=1e-8)

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_off_diagonal_nonnegative(self, model_cls):
        Q = model_cls().rate_matrix
        mask = ~np.eye(20, dtype=bool)
        assert np.all(Q[mask] >= 0)

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_diagonal_nonpositive(self, model_cls):
        Q = model_cls().rate_matrix
        assert np.all(np.diag(Q) <= 0)

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_fully_connected(self, model_cls):
        """All 380 off-diagonal entries are non-zero (no forbidden substitutions)."""
        Q = model_cls().rate_matrix
        mask = ~np.eye(20, dtype=bool)
        assert np.sum(np.abs(Q[mask]) > 1e-10) == 380

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_rate_scaling_average_rate_is_one(self, model_cls):
        """Average substitution rate = -sum(pi_i * Q_ii) should be ~1.0."""
        model = model_cls()
        Q = model.rate_matrix
        pi = model.equilibrium_frequencies
        avg_rate = -(pi * np.diag(Q)).sum()
        assert np.allclose(avg_rate, 1.0, atol=1e-6)


class TestDetailedBalance:
    """Time-reversibility: pi_i * Q_ij = pi_j * Q_ji."""

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_detailed_balance(self, model_cls):
        model = model_cls()
        Q = model.rate_matrix
        pi = model.equilibrium_frequencies

        for i in range(20):
            for j in range(i + 1, 20):
                lhs = pi[i] * Q[i, j]
                rhs = pi[j] * Q[j, i]
                assert np.allclose(lhs, rhs, atol=1e-8), \
                    f"Detailed balance failed for ({i},{j}): {lhs} != {rhs}"


class TestExchangeability:
    """Exchangeability matrix S is symmetric: Q_ij/pi_j = Q_ji/pi_i."""

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_exchangeability_matrix_symmetric(self, model_cls):
        model = model_cls()
        Q = model.rate_matrix
        pi = model.equilibrium_frequencies

        S = np.zeros((20, 20))
        for i in range(20):
            for j in range(20):
                if i != j and pi[j] > 0:
                    S[i, j] = Q[i, j] / pi[j]

        assert np.allclose(S, S.T, atol=1e-6)


class TestEigenvalueStructure:
    """Eigenvalue requirements for a valid rate matrix."""

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_one_zero_eigenvalue(self, model_cls):
        eigenvalues = model_cls().eigenvalues
        zero_evals = np.abs(eigenvalues) < 1e-8
        assert np.sum(zero_evals) == 1

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_remaining_eigenvalues_negative(self, model_cls):
        eigenvalues = model_cls().eigenvalues
        non_zero = eigenvalues[np.abs(eigenvalues) >= 1e-8]
        assert np.all(non_zero < 0)


class TestTransitionProbabilityProperties:
    """Mathematical properties of P(t) = exp(Qt)."""

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_identity_at_zero(self, model_cls):
        P_t = model_cls().transition_probability(1e-10)
        assert np.allclose(P_t, np.eye(20), atol=1e-3)

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_stochastic_across_time_range(self, model_cls):
        """P(t) is a valid stochastic matrix for multiple time values."""
        model = model_cls()
        for t in [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]:
            P_t = model.transition_probability(t)
            assert np.allclose(P_t.sum(axis=1), 1.0, atol=1e-6), \
                f"Row sums not 1.0 at t={t}"
            assert np.all(P_t >= -1e-10), f"Negative entries at t={t}"
            assert np.all(P_t <= 1.0 + 1e-10), f"Entries > 1 at t={t}"

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_stationary_distribution_invariance(self, model_cls):
        """pi * P(t) = pi for all t."""
        model = model_cls()
        pi = model.equilibrium_frequencies
        for t in [0.1, 1.0, 5.0]:
            pi_evolved = pi @ model.transition_probability(t)
            assert np.allclose(pi, pi_evolved, atol=1e-6), \
                f"Stationary distribution not invariant at t={t}"

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_semigroup_property(self, model_cls):
        """P(t1 + t2) = P(t1) * P(t2)."""
        model = model_cls()
        t1, t2 = 0.3, 0.7
        P_sum = model.transition_probability(t1 + t2)
        P_product = model.transition_probability(t1) @ model.transition_probability(t2)
        assert np.allclose(P_sum, P_product, atol=1e-6)

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_matrix_exponential_equivalence(self, model_cls):
        """Eigendecomposition matches scipy.linalg.expm."""
        model = model_cls()
        Q = model.rate_matrix
        for t in [0.1, 1.0]:
            P_eigen = model.transition_probability(t)
            P_expm = expm(Q * t)
            assert np.allclose(P_eigen, P_expm, atol=1e-6), \
                f"Eigendecomposition doesn't match expm at t={t}"

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_long_time_convergence_to_stationary(self, model_cls):
        """Each row of P(large t) converges to the equilibrium distribution."""
        model = model_cls()
        pi = model.equilibrium_frequencies
        P_t = model.transition_probability(100.0)
        for i in range(20):
            assert np.allclose(P_t[i, :], pi, atol=1e-3), \
                f"Row {i} of P(100) doesn't converge to pi"

    @pytest.mark.parametrize("model_cls", VALIDATION_MODELS)
    def test_caching_consistency(self, model_cls):
        """Same time returns identical result; close times return close results."""
        model = model_cls()
        P1 = model.transition_probability(1.5)
        P2 = model.transition_probability(1.5)
        assert np.array_equal(P1, P2)

        P3 = model.transition_probability(1.50001)
        assert np.allclose(P1, P3, atol=1e-4)


class TestCrossModelDistinctness:
    """Sanity check that models use distinct empirical data."""

    def test_protein_models_have_distinct_frequencies(self):
        """WAG, LG, and JTT equilibrium frequencies are pairwise different."""
        from simo.models.jtt import JTTModel

        models = [WAGModel(), LGModel(), JTTModel()]
        freqs = [m.equilibrium_frequencies for m in models]

        for i in range(len(freqs)):
            for j in range(i + 1, len(freqs)):
                assert not np.allclose(freqs[i], freqs[j], atol=1e-6), \
                    f"{models[i].name} and {models[j].name} have identical frequencies"
