"""Audit: mathematical property verification for all substitution models.

Checks detailed balance, rate normalization, P(t) correctness via scipy.expm,
row stochasticity, identity limit, and equilibrium frequency consistency.
"""
import pytest
import numpy as np
from scipy.linalg import expm

from simo.models.jtt import JTTModel
from simo.models.lg import LGModel
from simo.models.wag import WAGModel
from simo.models.jc import JCModel


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(params=["jtt", "lg", "wag", "jc"], ids=["JTT", "LG", "WAG", "JC"])
def model(request):
    """Instantiate each substitution model."""
    constructors = {
        "jtt": JTTModel,
        "lg": LGModel,
        "wag": WAGModel,
        "jc": JCModel,
    }
    return constructors[request.param]()


@pytest.fixture(params=["jtt", "lg", "wag"], ids=["JTT", "LG", "WAG"])
def protein_model(request):
    """Instantiate each protein substitution model."""
    constructors = {
        "jtt": JTTModel,
        "lg": LGModel,
        "wag": WAGModel,
    }
    return constructors[request.param]()


# ---------------------------------------------------------------------------
# Detailed balance: pi_i * Q_ij == pi_j * Q_ji
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestDetailedBalance:

    def test_detailed_balance(self, model):
        Q = model.rate_matrix
        pi = model.equilibrium_frequencies
        lhs = pi[:, None] * Q        # pi_i * Q_ij
        rhs = pi[None, :] * Q.T      # pi_j * Q_ji  (transposed view)
        np.testing.assert_allclose(lhs, rhs, atol=1e-10,
            err_msg="Detailed balance violated: pi_i * Q_ij != pi_j * Q_ji")


# ---------------------------------------------------------------------------
# Rate normalization: -sum(pi * diag(Q)) == 1
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestRateNormalization:

    def test_unit_rate(self, model):
        Q = model.rate_matrix
        pi = model.equilibrium_frequencies
        rate = -np.sum(pi * np.diag(Q))
        # Tolerance accounts for floating-point drift between the pi used
        # internally to build Q and the re-normalized pi from the property.
        np.testing.assert_allclose(rate, 1.0, atol=1e-6,
            err_msg=f"Expected unit rate, got {rate}")


# ---------------------------------------------------------------------------
# Q row sums == 0
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestRowSums:

    def test_q_row_sums_zero(self, model):
        Q = model.rate_matrix
        row_sums = Q.sum(axis=1)
        np.testing.assert_allclose(row_sums, 0.0, atol=1e-10,
            err_msg="Q row sums are not zero")

    def test_q_off_diagonal_non_negative(self, model):
        Q = model.rate_matrix
        n = Q.shape[0]
        for i in range(n):
            for j in range(n):
                if i != j:
                    assert Q[i, j] >= -1e-15, (
                        f"Negative off-diagonal: Q[{i},{j}] = {Q[i,j]}")


# ---------------------------------------------------------------------------
# P(t) cross-validation against scipy.linalg.expm
# ---------------------------------------------------------------------------

BRANCH_LENGTHS = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]


@pytest.mark.audit
class TestTransitionMatrixCrossValidation:

    @pytest.mark.parametrize("t", BRANCH_LENGTHS)
    def test_p_t_matches_expm(self, model, t):
        Q = model.rate_matrix
        P_eigen = model.transition_probability(t)
        P_expm = expm(Q * t)
        np.testing.assert_allclose(P_eigen, P_expm, atol=1e-7,
            err_msg=f"P(t={t}) diverges from scipy.expm")


# ---------------------------------------------------------------------------
# P(t) row stochasticity and non-negativity
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestTransitionMatrixProperties:

    @pytest.mark.parametrize("t", BRANCH_LENGTHS)
    def test_row_stochastic(self, model, t):
        P = model.transition_probability(t)
        row_sums = P.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-8,
            err_msg=f"P(t={t}) rows don't sum to 1")

    @pytest.mark.parametrize("t", BRANCH_LENGTHS)
    def test_non_negative(self, model, t):
        P = model.transition_probability(t)
        assert np.all(P >= -1e-10), (
            f"P(t={t}) has negative entries: min = {P.min()}")


# ---------------------------------------------------------------------------
# Identity limit: P(t -> 0) -> I
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestIdentityLimit:

    @pytest.mark.parametrize("t", [1e-10, 1e-8, 1e-6])
    def test_p_approaches_identity(self, model, t):
        P = model.transition_probability(t)
        n = P.shape[0]
        I = np.eye(n)
        np.testing.assert_allclose(P, I, atol=1e-5,
            err_msg=f"P(t={t}) not close to identity")


# ---------------------------------------------------------------------------
# Equilibrium frequencies: sum to 1, all positive
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestEquilibriumFrequencies:

    def test_sum_to_one(self, model):
        pi = model.equilibrium_frequencies
        np.testing.assert_allclose(pi.sum(), 1.0, atol=1e-12)

    def test_all_positive(self, model):
        pi = model.equilibrium_frequencies
        assert np.all(pi > 0), f"Non-positive frequencies: {pi[pi <= 0]}"

    def test_correct_size(self, model):
        pi = model.equilibrium_frequencies
        expected = 4 if isinstance(model, JCModel) else 20
        assert len(pi) == expected


# ---------------------------------------------------------------------------
# JC-specific: verify closed-form matches analytical formula
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestJCAnalytical:

    @pytest.mark.parametrize("t", BRANCH_LENGTHS)
    def test_closed_form(self, t):
        model = JCModel()
        P = model.transition_probability(t)
        exp_term = np.exp(-4.0 * t / 3.0)
        expected_diag = 0.25 + 0.75 * exp_term
        expected_off = 0.25 - 0.25 * exp_term

        for i in range(4):
            for j in range(4):
                expected = expected_diag if i == j else expected_off
                np.testing.assert_allclose(P[i, j], expected, atol=1e-12,
                    err_msg=f"JC P[{i},{j}] at t={t}")

    def test_uniform_equilibrium(self):
        model = JCModel()
        pi = model.equilibrium_frequencies
        np.testing.assert_allclose(pi, [0.25, 0.25, 0.25, 0.25], atol=1e-12)

    def test_rate_matrix_structure(self):
        model = JCModel()
        Q = model.rate_matrix
        for i in range(4):
            np.testing.assert_allclose(Q[i, i], -1.0, atol=1e-12)
            for j in range(4):
                if i != j:
                    np.testing.assert_allclose(Q[i, j], 1.0 / 3.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Stationarity: pi @ P(t) == pi
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestStationarity:

    @pytest.mark.parametrize("t", [0.1, 1.0, 5.0, 10.0])
    def test_pi_is_stationary(self, model, t):
        pi = model.equilibrium_frequencies
        P = model.transition_probability(t)
        pi_evolved = pi @ P
        np.testing.assert_allclose(pi_evolved, pi, atol=1e-8,
            err_msg=f"pi @ P(t={t}) != pi — stationarity violated")


# ---------------------------------------------------------------------------
# Eigenvalue structure
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestEigenvalueStructure:

    def test_largest_eigenvalue_zero(self, model):
        """The largest eigenvalue of a normalized Q should be 0."""
        Q = model.rate_matrix
        eigenvalues = np.linalg.eigvals(Q)
        max_real = np.max(eigenvalues.real)
        np.testing.assert_allclose(max_real, 0.0, atol=1e-8,
            err_msg=f"Largest eigenvalue is {max_real}, expected 0")

    def test_all_eigenvalues_non_positive(self, model):
        """All eigenvalues of Q should have non-positive real parts."""
        Q = model.rate_matrix
        eigenvalues = np.linalg.eigvals(Q)
        assert np.all(eigenvalues.real <= 1e-8), (
            f"Positive eigenvalue found: {eigenvalues[eigenvalues.real > 1e-8]}")
