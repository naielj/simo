# ABOUTME: Integration tests for rate variation with SubstitutionEvolver
# ABOUTME: Tests the interaction between GammaRateVariation and substitution algorithms

from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from simo.substitution import SubstitutionEvolver
from simo.rate_variation import GammaRateVariation
from simo.config import SimulationConfig
from simo.models.jtt import JTTModel


class _RateSpecificMatrixModel:
    """Deterministic model whose transition rows depend on rate multiplier."""

    alphabet_size = 3
    name = "rate-specific-matrix-test"
    supports_rate_variation = True
    rate_matrix = np.eye(3)
    equilibrium_frequencies = np.full(3, 1 / 3)

    def __init__(self):
        self.requested_rates: list[float] = []

    def transition_probability(self, t: float) -> np.ndarray:
        return np.eye(self.alphabet_size)

    def transition_probability_with_rate(
        self,
        t: float,
        rate_multiplier: float,
    ) -> np.ndarray:
        self.requested_rates.append(rate_multiplier)
        rate_to_state = {0.5: 0, 1.0: 1, 2.0: 2}
        state = rate_to_state[rate_multiplier]
        matrix = np.zeros((self.alphabet_size, self.alphabet_size))
        matrix[:, state] = 1.0
        return matrix


class TestSubstitutionEvolverRateVariation:
    """Test SubstitutionEvolver integration with rate variation."""
    
    @pytest.fixture
    def mock_model(self):
        """Create a mock substitution model for testing."""
        model = Mock()
        model.alphabet_size = 20
        model.name = "test_model"
        model.supports_rate_variation = True
        
        # Create a simple transition matrix (identity-like for testing)
        identity = np.eye(20) * 0.9 + np.ones((20, 20)) * 0.005
        model.transition_probability.return_value = identity
        model.transition_probability_with_rate.return_value = identity
        
        # Mock rate matrix for Gillespie
        Q = np.ones((20, 20)) * 0.01
        np.fill_diagonal(Q, -0.19)  # Row sums = 0
        model.rate_matrix = Q
        
        return model
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return SimulationConfig(
            tree="(A:0.1,B:0.1);",
            root_length=50,
            sequence_type="protein",
            enable_substitutions=True,
            substitution_algorithm="matrix",
            random_seed=42
        )
    
    @pytest.fixture
    def rng(self):
        """Create reproducible RNG."""
        return np.random.default_rng(seed=12345)
    
    def test_set_site_rate_multipliers_valid(self, mock_model, config, rng):
        """Test setting valid rate multipliers."""
        evolver = SubstitutionEvolver(mock_model, config, rng)
        
        rate_multipliers = np.array([0.5, 1.0, 1.5, 2.0])
        evolver.set_site_rate_multipliers(rate_multipliers)
        
        assert evolver.site_rate_multipliers is not None
        np.testing.assert_array_equal(evolver.site_rate_multipliers, rate_multipliers)
    
    def test_set_site_rate_multipliers_none(self, mock_model, config, rng):
        """Test clearing rate multipliers."""
        evolver = SubstitutionEvolver(mock_model, config, rng)
        
        # Set some rates first
        evolver.set_site_rate_multipliers(np.array([1.0, 2.0]))
        assert evolver.site_rate_multipliers is not None
        
        # Clear rates
        evolver.set_site_rate_multipliers(None)
        assert evolver.site_rate_multipliers is None
    
    def test_set_site_rate_multipliers_invalid(self, mock_model, config, rng):
        """Test setting invalid rate multipliers."""
        evolver = SubstitutionEvolver(mock_model, config, rng)
        
        # Empty array
        with pytest.raises(ValueError, match="rate_multipliers cannot be empty"):
            evolver.set_site_rate_multipliers(np.array([]))
        
        # Negative rates
        with pytest.raises(ValueError, match="All rate multipliers must be positive"):
            evolver.set_site_rate_multipliers(np.array([1.0, -0.5, 2.0]))
        
        # Zero rates
        with pytest.raises(ValueError, match="All rate multipliers must be positive"):
            evolver.set_site_rate_multipliers(np.array([1.0, 0.0, 2.0]))
    
    def test_matrix_evolution_with_rate_variation(self, mock_model, config, rng):
        """Test matrix-based evolution with rate variation."""
        evolver = SubstitutionEvolver(mock_model, config, rng)
        
        sequence = [0, 1, 2, 3]  # 4 amino acids
        rate_multipliers = np.array([0.5, 1.0, 1.5, 2.0])
        evolver.set_site_rate_multipliers(rate_multipliers)
        
        # Evolve sequence
        evolved = evolver.evolve_branch_substitutions_matrix(sequence, 0.1)
        
        assert len(evolved) == len(sequence)
        assert all(0 <= aa < 20 for aa in evolved)

    def test_matrix_evolution_uses_rate_specific_transition_rows(self, config):
        """Each site must sample from the transition matrix for its own rate."""
        model = _RateSpecificMatrixModel()
        rng = MagicMock(spec=np.random.Generator)
        rng.random.return_value = np.array([0.25, 0.25, 0.25])
        evolver = SubstitutionEvolver(model, config, rng)
        evolver.set_site_rate_multipliers(np.array([0.5, 1.0, 2.0]))

        evolved = evolver.evolve_branch_substitutions_matrix([0, 1, 2], 0.1)

        assert evolved == [0, 1, 2]
        assert sorted(model.requested_rates) == [0.5, 1.0, 2.0]
    
    def test_matrix_evolution_length_mismatch(self, mock_model, config, rng):
        """Test matrix evolution with mismatched rate multiplier length."""
        evolver = SubstitutionEvolver(mock_model, config, rng)
        
        sequence = [0, 1, 2, 3]  # 4 amino acids
        rate_multipliers = np.array([0.5, 1.0, 1.5])  # Only 3 rates
        evolver.set_site_rate_multipliers(rate_multipliers)
        
        with pytest.raises(ValueError, match="Rate multipliers length 3 != sequence length 4"):
            evolver.evolve_branch_substitutions_matrix(sequence, 0.1)
    
    def test_gillespie_evolution_with_rate_variation(self, mock_model, config, rng):
        """Test Gillespie evolution with rate variation."""
        config.substitution_algorithm = "gillespie"
        evolver = SubstitutionEvolver(mock_model, config, rng)
        
        sequence = [0, 1, 2, 3]
        rate_multipliers = np.array([0.5, 1.0, 1.5, 2.0])
        evolver.set_site_rate_multipliers(rate_multipliers)
        
        # Evolve sequence
        evolved = evolver.evolve_branch_substitutions_gillespie(sequence, 0.01)  # Short time to reduce randomness
        
        assert len(evolved) == len(sequence)
        assert all(0 <= aa < 20 for aa in evolved)
    
    def test_gillespie_evolution_length_mismatch(self, mock_model, config, rng):
        """Test Gillespie evolution with mismatched rate multiplier length."""
        config.substitution_algorithm = "gillespie"
        evolver = SubstitutionEvolver(mock_model, config, rng)
        
        sequence = [0, 1, 2, 3]
        rate_multipliers = np.array([0.5, 1.0])  # Only 2 rates
        evolver.set_site_rate_multipliers(rate_multipliers)
        
        with pytest.raises(ValueError, match="Rate multipliers length 2 != sequence length 4"):
            evolver.evolve_branch_substitutions_gillespie(sequence, 0.1)
    
class TestRateVariationWithJTTModel:
    """Test rate variation with real JTT model."""
    
    @pytest.fixture
    def jtt_model(self):
        """Create a JTT model for testing."""
        model = JTTModel()
        model.compute_model()  # Ensure model is computed
        return model
    
    @pytest.fixture
    def config(self):
        """Create test configuration for JTT."""
        return SimulationConfig(
            tree="(A:0.1,B:0.1);",
            root_length=20,
            sequence_type="protein",
            enable_substitutions=True,
            substitution_model="jtt",
            substitution_algorithm="matrix",
            random_seed=42
        )
    
    def test_jtt_supports_rate_variation(self, jtt_model):
        """Test that JTT model supports rate variation."""
        assert jtt_model.supports_rate_variation is True
    
    def test_jtt_transition_probability_with_rate(self, jtt_model):
        """Test JTT rate-scaled transition probabilities."""
        base_time = 0.1
        rate_multiplier = 2.0
        
        # Get rate-scaled matrix
        P_scaled = jtt_model.transition_probability_with_rate(base_time, rate_multiplier)
        
        # Get equivalent matrix using standard method
        P_equivalent = jtt_model.transition_probability(base_time * rate_multiplier)
        
        # Should be identical
        np.testing.assert_array_almost_equal(P_scaled, P_equivalent)
    
    def test_jtt_transition_probability_with_rate_invalid(self, jtt_model):
        """Test JTT rate-scaled probabilities with invalid rates."""
        from simo.models.jtt import JTTModelError
        
        with pytest.raises(JTTModelError, match="rate_multiplier must be positive"):
            jtt_model.transition_probability_with_rate(0.1, 0.0)
        
        with pytest.raises(JTTModelError, match="rate_multiplier must be positive"):
            jtt_model.transition_probability_with_rate(0.1, -1.0)
    
    def test_matrix_evolution_with_jtt_and_rate_variation(self, jtt_model, config):
        """Test matrix evolution with JTT model and rate variation."""
        rng = np.random.default_rng(seed=42)
        evolver = SubstitutionEvolver(jtt_model, config, rng)
        
        # Set up gamma rate variation
        gamma_model = GammaRateVariation(alpha=0.5, k=4)
        sequence_length = 10
        site_categories = gamma_model.assign_site_categories(sequence_length, rng)
        rate_multipliers = gamma_model.get_site_rate_multipliers(site_categories)
        evolver.set_site_rate_multipliers(rate_multipliers)
        
        # Create test sequence
        sequence = list(rng.choice(20, size=sequence_length))
        
        # Evolve sequence
        evolved = evolver.evolve_branch_substitutions_matrix(sequence, 0.1)
        
        assert len(evolved) == len(sequence)
        assert all(0 <= aa < 20 for aa in evolved)
    
    def test_gillespie_evolution_with_jtt_and_rate_variation(self, jtt_model, config):
        """Test Gillespie evolution with JTT model and rate variation."""
        config.substitution_algorithm = "gillespie"
        rng = np.random.default_rng(seed=42)
        evolver = SubstitutionEvolver(jtt_model, config, rng)
        
        # Set up gamma rate variation
        gamma_model = GammaRateVariation(alpha=1.0, k=4)
        sequence_length = 8
        site_categories = gamma_model.assign_site_categories(sequence_length, rng)
        rate_multipliers = gamma_model.get_site_rate_multipliers(site_categories)
        evolver.set_site_rate_multipliers(rate_multipliers)
        
        # Create test sequence
        sequence = list(rng.choice(20, size=sequence_length))
        
        # Evolve sequence (short time to reduce stochasticity)
        evolved = evolver.evolve_branch_substitutions_gillespie(sequence, 0.01)
        
        assert len(evolved) == len(sequence)
        assert all(0 <= aa < 20 for aa in evolved)


class TestRateVariationReproducibility:
    """Test reproducibility of rate variation with fixed seeds."""
    
    def test_matrix_evolution_reproducible(self):
        """Test that matrix evolution with rate variation is reproducible."""
        config = SimulationConfig(
            tree="(A:0.1,B:0.1);",
            root_length=15,
            sequence_type="protein",
            enable_substitutions=True,
            substitution_algorithm="matrix",
            random_seed=12345
        )
        
        jtt_model = JTTModel()
        
        # Run evolution twice with same seed
        results = []
        for _ in range(2):
            rng = np.random.default_rng(seed=54321)
            evolver = SubstitutionEvolver(jtt_model, config, rng)
            
            # Set up identical rate variation
            gamma_model = GammaRateVariation(alpha=0.5, k=4)
            site_rng = np.random.default_rng(seed=98765)
            sequence_length = 12
            site_categories = gamma_model.assign_site_categories(sequence_length, site_rng)
            rate_multipliers = gamma_model.get_site_rate_multipliers(site_categories)
            evolver.set_site_rate_multipliers(rate_multipliers)
            
            # Evolve identical sequence
            sequence = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            evolved = evolver.evolve_branch_substitutions_matrix(sequence, 0.1)
            results.append(evolved)
        
        # Results should be identical
        assert results[0] == results[1]
    
    def test_gillespie_evolution_reproducible(self):
        """Test that Gillespie evolution with rate variation is reproducible."""
        config = SimulationConfig(
            tree="(A:0.1,B:0.1);",
            root_length=8,
            sequence_type="protein",
            enable_substitutions=True,
            substitution_algorithm="gillespie",
            random_seed=12345
        )
        
        jtt_model = JTTModel()
        
        # Run evolution twice with same seed
        results = []
        for _ in range(2):
            rng = np.random.default_rng(seed=54321)
            evolver = SubstitutionEvolver(jtt_model, config, rng)
            
            # Set up identical rate variation
            gamma_model = GammaRateVariation(alpha=1.0, k=4)
            site_rng = np.random.default_rng(seed=98765)
            sequence_length = 6
            site_categories = gamma_model.assign_site_categories(sequence_length, site_rng)
            rate_multipliers = gamma_model.get_site_rate_multipliers(site_categories)
            evolver.set_site_rate_multipliers(rate_multipliers)
            
            # Evolve identical sequence
            sequence = [0, 5, 10, 15, 19, 1]
            evolved = evolver.evolve_branch_substitutions_gillespie(sequence, 0.02)  # Short time
            results.append(evolved)
        
        # Results should be identical
        assert results[0] == results[1]
