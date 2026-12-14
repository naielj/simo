import pytest
import numpy as np
from simo.models.jc import JCModel, JCModelError


class TestJCModel:
    """Smoke tests for JC substitution model (exploratory mode)."""

    def test_model_initialization(self):
        """Test basic model initialization."""
        model = JCModel()
        assert model._is_computed
        assert model.config.NUM_NUCLEOTIDES == 4

    def test_equilibrium_frequencies(self):
        """Test equilibrium frequencies are uniform."""
        model = JCModel()
        freqs = model.equilibrium_frequencies
        assert len(freqs) == 4
        assert np.allclose(freqs, 0.25)

    def test_transition_probability_basic(self):
        """Test basic transition probability calculation."""
        model = JCModel()
        P_t = model.transition_probability(1.0)

        assert P_t.shape == (4, 4)
        assert np.allclose(P_t.sum(axis=1), 1.0)
        assert np.all(P_t >= 0)
        assert np.all(P_t <= 1)

    def test_transition_probability_small_time(self):
        """Test transition probability at very small time approaches identity."""
        model = JCModel()
        P_t = model.transition_probability(1e-6)

        identity = np.eye(4)
        assert np.allclose(P_t, identity, atol=1e-3)

    def test_transition_probability_analytical(self):
        """Test transition probability matches analytical JC solution."""
        model = JCModel()
        t = 1.0

        P_t = model.transition_probability(t)

        exp_term = np.exp(-4.0 * t / 3.0)
        expected_diag = 0.25 + 0.75 * exp_term
        expected_off = 0.25 - 0.25 * exp_term

        assert np.allclose(np.diag(P_t), expected_diag)
        for i in range(4):
            for j in range(4):
                if i != j:
                    assert np.isclose(P_t[i, j], expected_off)

    def test_model_validation(self):
        """Test model property validation passes."""
        model = JCModel()
        validation_results = model.validate_model_properties()

        for test_name, passed in validation_results.items():
            assert passed, f"Validation failed for {test_name}"

    def test_rate_matrix_properties(self):
        """Test rate matrix has correct properties."""
        model = JCModel()
        Q = model.rate_matrix

        assert Q.shape == (4, 4)
        assert np.allclose(Q.sum(axis=1), 0, atol=1e-8)

        for i in range(4):
            for j in range(4):
                if i != j:
                    assert np.isclose(Q[i, j], 1.0 / 3.0)
                else:
                    assert np.isclose(Q[i, j], -1.0)

    def test_rate_variation_support(self):
        """Test rate variation is supported."""
        model = JCModel()
        assert model.supports_rate_variation

        P_scaled = model.transition_probability_with_rate(1.0, 2.0)
        P_direct = model.transition_probability(2.0)
        assert np.allclose(P_scaled, P_direct)

    def test_registry_loading(self):
        """Test model can be loaded from registry."""
        from simo.models.registry import load_model

        model = load_model("jc")
        assert isinstance(model, JCModel)
        assert model.name == "jc"

    def test_invalid_time(self):
        """Test invalid time values raise errors."""
        model = JCModel()

        with pytest.raises(JCModelError):
            model.transition_probability(-1.0)

        # Very small times return identity matrix (no evolution)
        P_small = model.transition_probability(1e-16)
        assert np.allclose(P_small, np.eye(4), atol=1e-10)
