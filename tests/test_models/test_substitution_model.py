"""Protocol-level tests for protein substitution models.

Parametrized over JTT, LG, and WAG to verify the SubstitutionModel contract
without asserting on internal state. Replaces the per-model test_jtt.py,
test_lg.py, and test_wag.py files.
"""

import pytest
import numpy as np

from simo.models.jtt import JTTModel, JTTConfig, JTTModelError
from simo.models.lg import LGModel, LGConfig, LGModelError
from simo.models.wag import WAGModel, WAGConfig, WAGModelError

# Lookup tables for model-specific types
MODEL_ERROR = {
    JTTModel: JTTModelError,
    LGModel: LGModelError,
    WAGModel: WAGModelError,
}

MODEL_CONFIG = {
    JTTModel: JTTConfig,
    LGModel: LGConfig,
    WAGModel: WAGConfig,
}

PROTEIN_MODELS = [
    pytest.param(JTTModel, id="jtt"),
    pytest.param(LGModel, id="lg"),
    pytest.param(WAGModel, id="wag"),
]


class TestProteinModelProtocol:
    """Contract tests: observable properties that all protein models must satisfy."""

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_alphabet_size(self, model_cls):
        assert model_cls().alphabet_size == 20

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_name_is_nonempty_string(self, model_cls):
        name = model_cls().name
        assert isinstance(name, str) and len(name) > 0

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_equilibrium_frequencies(self, model_cls):
        freqs = model_cls().equilibrium_frequencies
        assert len(freqs) == 20
        assert np.allclose(freqs.sum(), 1.0)
        assert np.all(freqs > 0)

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_transition_probability_identity_at_zero(self, model_cls):
        P_t = model_cls().transition_probability(1e-6)
        assert np.allclose(P_t, np.eye(20), atol=1e-3)

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_transition_probability_row_stochastic(self, model_cls):
        P_t = model_cls().transition_probability(1.0)
        assert P_t.shape == (20, 20)
        assert np.allclose(P_t.sum(axis=1), 1.0)
        assert np.all(P_t >= 0)
        assert np.all(P_t <= 1)

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_transition_probability_very_small_time(self, model_cls):
        P_small = model_cls().transition_probability(1e-16)
        assert np.allclose(P_small, np.eye(20), atol=1e-10)

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_transition_probability_negative_time_raises(self, model_cls):
        with pytest.raises(MODEL_ERROR[model_cls]):
            model_cls().transition_probability(-1.0)

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_transition_probability_nan_time_raises(self, model_cls):
        with pytest.raises(MODEL_ERROR[model_cls]):
            model_cls().transition_probability(np.nan)

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_rate_matrix_rows_sum_to_zero(self, model_cls):
        Q = model_cls().rate_matrix
        assert np.allclose(Q.sum(axis=1), 0, atol=1e-8)

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_rate_matrix_off_diagonal_nonnegative(self, model_cls):
        Q = model_cls().rate_matrix
        mask = ~np.eye(20, dtype=bool)
        assert np.all(Q[mask] >= 0)

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_eigenvalue_structure(self, model_cls):
        eigenvalues = model_cls().eigenvalues
        zero_evals = np.abs(eigenvalues) < 1e-8
        assert np.sum(zero_evals) == 1
        assert np.all(eigenvalues[~zero_evals] < 0)

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_supports_rate_variation(self, model_cls):
        assert model_cls().supports_rate_variation is True

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_transition_probability_with_rate(self, model_cls):
        model = model_cls()
        P_direct = model.transition_probability(1.0)
        P_scaled = model.transition_probability_with_rate(0.5, 2.0)
        assert np.allclose(P_direct, P_scaled, atol=1e-6)

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_transition_probability_with_negative_rate_raises(self, model_cls):
        with pytest.raises(MODEL_ERROR[model_cls]):
            model_cls().transition_probability_with_rate(1.0, -1.0)

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_validate_model_properties(self, model_cls):
        results = model_cls().validate_model_properties()
        for test_name, passed in results.items():
            assert passed, f"{model_cls.__name__} validation failed: {test_name}"

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_caching_returns_identical_result(self, model_cls):
        model = model_cls()
        P_t1 = model.transition_probability(1.0)
        P_t2 = model.transition_probability(1.0)
        assert np.array_equal(P_t1, P_t2)

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_multiple_time_points(self, model_cls):
        model = model_cls()
        for t in [0.1, 0.5, 1.0, 2.0, 5.0]:
            P_t = model.transition_probability(t)
            assert P_t.shape == (20, 20)
            assert np.allclose(P_t.sum(axis=1), 1.0)
            assert np.all(P_t >= 0)


class TestProteinModelConfig:
    """Config defaults and immutability for protein model configurations."""

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_default_num_amino_acids(self, model_cls):
        assert MODEL_CONFIG[model_cls]().NUM_AMINO_ACIDS == 20

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_default_zero_tolerance(self, model_cls):
        assert MODEL_CONFIG[model_cls]().ZERO_TOLERANCE == 1e-8

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_config_is_frozen(self, model_cls):
        config = MODEL_CONFIG[model_cls]()
        with pytest.raises(Exception):
            config.NUM_AMINO_ACIDS = 21

    @pytest.mark.parametrize("model_cls", PROTEIN_MODELS)
    def test_custom_config(self, model_cls):
        config = MODEL_CONFIG[model_cls](ZERO_TOLERANCE=1e-10, CACHE_SIZE=64)
        model = model_cls(config)
        assert model.config.ZERO_TOLERANCE == 1e-10
        P_t = model.transition_probability(1.0)
        assert P_t.shape == (20, 20)


class TestJTTBackwardCompatibility:
    """Legacy public functions preserved for backward compatibility."""

    def test_compute_jtt_model_function(self):
        from simo.models.jtt import compute_jtt_model

        Q, eigenvalues, Y, Y_inv, pi = compute_jtt_model()
        assert Q.shape == (20, 20)
        assert eigenvalues.shape == (20,)
        assert Y.shape == (20, 20)
        assert Y_inv.shape == (20, 20)
        assert pi.shape == (20,)

    def test_calculate_p_t_function(self):
        from simo.models.jtt import compute_jtt_model, calculate_p_t

        _, eigenvalues, Y, Y_inv, _ = compute_jtt_model()
        P_t = calculate_p_t(1.0, eigenvalues, Y, Y_inv)
        assert P_t.shape == (20, 20)
        assert np.allclose(P_t.sum(axis=1), 1.0)
