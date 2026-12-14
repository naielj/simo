# ABOUTME: Comprehensive tests for pluggable substitution model interface
# ABOUTME: Tests protocol compliance, registry functionality, and evolver integration

import pytest
import numpy as np
from unittest.mock import Mock

from simo.models.base import SubstitutionModel
from simo.models.registry import (
    register_model, load_model, list_available_models,
    is_model_registered, clear_registry
)
from simo.models.jtt import JTTModel
from simo.substitution import SubstitutionEvolver
from simo.config import SimulationConfig


class TestSubstitutionModelProtocol:
    """Test the SubstitutionModel protocol interface"""

    def test_protocol_compliance_jtt_model(self):
        """Test that JTTModel implements the SubstitutionModel protocol"""
        model = JTTModel()

        # Check protocol attributes and methods exist
        assert hasattr(model, 'alphabet_size')
        assert hasattr(model, 'name')
        assert hasattr(model, 'transition_probability')

        # Check attribute types
        assert isinstance(model.alphabet_size, int)
        assert model.alphabet_size == 20

        # Check name property
        assert isinstance(model.name, str)
        assert model.name == "jtt"

        # Check transition_probability method
        P_t = model.transition_probability(0.1)
        assert isinstance(P_t, np.ndarray)
        assert P_t.shape == (20, 20)

        # Verify P_t is stochastic (rows sum to 1)
        row_sums = P_t.sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-6)

        # Verify all probabilities are non-negative
        assert np.all(P_t >= 0)

    def test_protocol_compliance_mock_model(self):
        """Test protocol compliance with a mock model"""

        class MockModel:
            alphabet_size: int = 4

            @property
            def name(self) -> str:
                return "mock"

            def transition_probability(self, t: float) -> np.ndarray:
                # Return identity matrix for t=0, uniform for t>0
                if t == 0:
                    return np.eye(4)
                else:
                    return np.full((4, 4), 0.25)

        model = MockModel()

        # Test basic protocol compliance
        assert model.alphabet_size == 4
        assert model.name == "mock"

        # Test transition probabilities
        P_0 = model.transition_probability(0.0)
        assert np.allclose(P_0, np.eye(4))

        P_t = model.transition_probability(1.0)
        expected = np.full((4, 4), 0.25)
        assert np.allclose(P_t, expected)


class TestModelRegistry:
    """Test the model registry and factory system"""

    def test_register_and_load_model(self, clean_model_registry):
        """Test basic model registration and loading"""
        clear_registry()

        @register_model("test")
        class TestModel:
            alphabet_size: int = 4

            @property
            def name(self) -> str:
                return "test"

            def transition_probability(self, t: float) -> np.ndarray:
                return np.eye(4)

        # Test registration
        assert is_model_registered("test")
        assert is_model_registered("TEST")  # Case insensitive
        assert "test" in list_available_models()

        # Test loading
        model = load_model("test")
        assert isinstance(model, TestModel)
        assert model.name == "test"
        assert model.alphabet_size == 4

        # Test case insensitive loading
        model2 = load_model("TEST")
        assert isinstance(model2, TestModel)

    def test_register_duplicate_name_raises_error(self, clean_model_registry):
        """Test that registering duplicate names raises an error"""
        clear_registry()

        @register_model("duplicate")
        class FirstModel:
            alphabet_size: int = 2
            @property
            def name(self) -> str:
                return "duplicate"
            def transition_probability(self, t: float) -> np.ndarray:
                return np.eye(2)

        # Attempting to register same name should raise ValueError
        with pytest.raises(ValueError, match="already registered"):
            @register_model("duplicate")
            class SecondModel:
                pass

    def test_load_unknown_model_raises_error(self, clean_model_registry):
        """Test that loading unknown model raises informative error"""
        clear_registry()
        with pytest.raises(ValueError, match="Unknown substitution model"):
            load_model("nonexistent")

    def test_load_model_with_kwargs(self, clean_model_registry):
        """Test loading model with constructor arguments"""
        clear_registry()

        @register_model("configurable")
        class ConfigurableModel:
            alphabet_size: int = 4

            def __init__(self, param: str = "default"):
                self.param = param

            @property
            def name(self) -> str:
                return "configurable"

            def transition_probability(self, t: float) -> np.ndarray:
                return np.eye(4)

        # Test loading with default parameters
        model1 = load_model("configurable")
        assert model1.param == "default"

        # Test loading with custom parameters
        model2 = load_model("configurable", param="custom")
        assert model2.param == "custom"

    def test_load_model_construction_failure(self, clean_model_registry):
        """Test handling of model construction failures"""
        clear_registry()

        @register_model("failing")
        class FailingModel:
            def __init__(self, required_param):
                if required_param is None:
                    raise ValueError("required_param cannot be None")
                self.required_param = required_param

            @property
            def name(self) -> str:
                return "failing"

            def transition_probability(self, t: float) -> np.ndarray:
                return np.eye(2)

        # Should raise ValueError with helpful message
        with pytest.raises(ValueError, match="Failed to initialize model 'failing'"):
            load_model("failing")

    def test_jtt_model_registered_by_default(self):
        """Test that JTT model is automatically registered"""
        assert is_model_registered("jtt")
        assert "jtt" in list_available_models()

        model = load_model("jtt")
        assert model.name == "jtt"
        assert model.alphabet_size == 20

    def test_wag_model_registered_by_default(self):
        """Test that WAG model is automatically registered"""
        assert is_model_registered("wag")
        assert "wag" in list_available_models()

        model = load_model("wag")
        assert model.name == "wag"
        assert model.alphabet_size == 20

    def test_wag_model_case_insensitive(self):
        """Test WAG loading is case insensitive"""
        model1 = load_model("wag")
        model2 = load_model("WAG")
        model3 = load_model("Wag")

        assert model1.name == model2.name == model3.name == "wag"

    def test_lg_model_registered_by_default(self):
        """Test that LG model is automatically registered"""
        assert is_model_registered("lg")
        assert "lg" in list_available_models()

        model = load_model("lg")
        assert model.name == "lg"
        assert model.alphabet_size == 20

    def test_lg_model_case_insensitive(self):
        """Test LG loading is case insensitive"""
        model1 = load_model("lg")
        model2 = load_model("LG")
        model3 = load_model("Lg")

        assert model1.name == model2.name == model3.name == "lg"

    def test_all_builtin_models_available(self):
        """Test that all built-in models are available"""
        available = sorted(list_available_models())
        assert 'jtt' in available
        assert 'lg' in available
        assert 'wag' in available
        assert 'jc' in available


class TestSubstitutionEvolverIntegration:
    """Test SubstitutionEvolver integration with pluggable models"""

    @pytest.fixture
    def config(self):
        return SimulationConfig(
            random_seed=42,
            substitution_algorithm="matrix",
            sequence_type="protein",
            enable_substitutions=True
        )

    @pytest.fixture
    def rng(self):
        return np.random.default_rng(42)

    @pytest.fixture
    def mock_model(self):
        model = Mock(spec=SubstitutionModel)
        model.alphabet_size = 20
        model.name = "mock"
        identity = np.eye(20)
        model.transition_probability.return_value = identity
        Q = -np.eye(20)
        Q += np.full((20, 20), 1.0 / 19.0)
        np.fill_diagonal(Q, -1.0)
        model.rate_matrix = Q
        return model

    def test_evolver_constructor_with_model_injection(self, mock_model, config, rng):
        """Test SubstitutionEvolver constructor with model injection"""
        evolver = SubstitutionEvolver(
            model=mock_model,
            config=config,
            rng=rng,
            substitution_rate=1.0
        )

        assert evolver.model is mock_model
        assert evolver.config is config
        assert evolver.rng is rng
        assert evolver.substitution_rate == 1.0

    def test_evolver_constructor_validation(self, mock_model, config, rng):
        """Test SubstitutionEvolver constructor validation"""

        with pytest.raises(ValueError, match="model parameter is required"):
            SubstitutionEvolver(None, config, rng)

        with pytest.raises(ValueError, match="config parameter is required"):
            SubstitutionEvolver(mock_model, None, rng)

        with pytest.raises(ValueError, match="rng parameter is required"):
            SubstitutionEvolver(mock_model, config, None)

        with pytest.raises(TypeError, match="must be a numpy.random.Generator"):
            SubstitutionEvolver(mock_model, config, "not_rng")

    def test_evolver_matrix_algorithm_uses_model(self, mock_model, config, rng):
        """Test that matrix algorithm uses the injected model"""
        evolver = SubstitutionEvolver(
            model=mock_model,
            config=config,
            rng=rng
        )

        sequence = [0, 5, 10, 15]
        branch_length = 0.1

        result = evolver.evolve_branch_substitutions_matrix(sequence, branch_length)

        mock_model.transition_probability.assert_called_once_with(branch_length)
        assert result == sequence

    def test_evolver_gillespie_algorithm_requires_rate_matrix(self, config, rng):
        """Test that Gillespie algorithm requires rate_matrix property"""
        mock_without_rate_matrix = Mock()
        mock_without_rate_matrix.alphabet_size = 20
        mock_without_rate_matrix.name = "no_rate_matrix"
        mock_without_rate_matrix.transition_probability = Mock()
        mock_without_rate_matrix.supports_rate_variation = False
        del mock_without_rate_matrix.rate_matrix

        evolver = SubstitutionEvolver(
            model=mock_without_rate_matrix,
            config=config,
            rng=rng
        )

        with pytest.raises(ValueError, match="does not support Gillespie algorithm"):
            evolver.evolve_branch_substitutions_gillespie([0, 1, 2], 0.1)

    def test_evolver_with_jtt_model_integration(self, config, rng):
        """Test evolver integration with real JTT model"""
        jtt_model = JTTModel()

        evolver = SubstitutionEvolver(
            model=jtt_model,
            config=config,
            rng=rng
        )

        sequence = [0, 5, 10, 15, 19]
        result = evolver.evolve_branch(sequence, 0.01)

        assert len(result) == len(sequence)
        assert all(0 <= aa < 20 for aa in result)

    def test_evolver_with_wag_model_integration(self, config, rng):
        """Test evolver integration with real WAG model"""
        from simo.models.wag import WAGModel

        wag_model = WAGModel()

        evolver = SubstitutionEvolver(
            model=wag_model,
            config=config,
            rng=rng
        )

        sequence = [0, 5, 10, 15, 19]
        result = evolver.evolve_branch(sequence, 0.01)

        assert len(result) == len(sequence)
        assert all(0 <= aa < 20 for aa in result)

    def test_evolver_with_lg_model_integration(self, config, rng):
        """Test evolver works with LG model"""
        from simo.models.lg import LGModel

        lg_model = LGModel()

        evolver = SubstitutionEvolver(
            model=lg_model,
            config=config,
            rng=rng
        )

        sequence = [0, 5, 10, 15, 19]
        evolved = evolver.evolve_branch(sequence, 0.5)

        assert len(evolved) == len(sequence)
        assert all(0 <= aa < 20 for aa in evolved)

    def test_lg_vs_wag_produces_different_results(self, config):
        """Ensure LG and WAG produce statistically different outputs"""
        from simo.models.wag import WAGModel
        from simo.models.lg import LGModel

        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)

        wag_model = WAGModel()
        lg_model = LGModel()

        evolver_wag = SubstitutionEvolver(wag_model, config, rng1)
        evolver_lg = SubstitutionEvolver(lg_model, config, rng2)

        sequence = list(range(20)) * 10
        evolved_wag = evolver_wag.evolve_branch(sequence, 1.0)
        evolved_lg = evolver_lg.evolve_branch(sequence, 1.0)

        assert evolved_wag != evolved_lg

    def test_evolver_algorithm_selection(self, mock_model, rng):
        """Test that evolver correctly selects algorithm based on config"""
        matrix_config = SimulationConfig(substitution_algorithm="matrix")
        matrix_evolver = SubstitutionEvolver(mock_model, matrix_config, rng)
        assert matrix_evolver.algorithm == "matrix"

        gillespie_config = SimulationConfig(
            substitution_algorithm="gillespie",
            sequence_type="protein",
            enable_substitutions=True
        )
        gillespie_evolver = SubstitutionEvolver(mock_model, gillespie_config, rng)
        assert gillespie_evolver.algorithm == "gillespie"


class TestBackwardCompatibility:
    """Test backward compatibility with existing code"""

    def test_jtt_model_legacy_interface(self):
        """Test that JTTModel maintains legacy interface"""
        model = JTTModel()

        assert hasattr(model, 'compute_model')
        assert hasattr(model, 'rate_matrix')
        assert hasattr(model, 'equilibrium_frequencies')

        assert model.alphabet_size == 20
        assert model.name == "jtt"

        P_t = model.transition_probability(0.1)
        assert P_t.shape == (20, 20)

    def test_default_model_behavior(self, clean_model_registry):
        """Test that default behavior uses JTT model"""
        clear_registry()

        # Re-register JTT by importing and calling register directly
        from simo.models.jtt import JTTModel as JTT
        register_model("jtt")(JTT)

        model = load_model("jtt")
        assert model.name == "jtt"
        assert model.alphabet_size == 20
