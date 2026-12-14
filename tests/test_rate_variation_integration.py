# ABOUTME: End-to-end integration tests for gamma rate variation
# ABOUTME: Tests the complete workflow from CLI to simulation output

import pytest

from simo.config import SimulationConfig
from simo.msa import MSA
from simo.rate_variation import validate_yang_reference_values
from simo.simulator import Simulator

PROTEIN_ALPHABET = set("ACDEFGHIKLMNPQRSTVWY")


def _assert_protein_alignment(
    msa: MSA,
    expected_taxa: set[str] | None = None,
    expected_length: int | None = None,
) -> None:
    if expected_taxa is not None:
        assert set(msa.alignments) == expected_taxa

    sequences = list(msa.alignments.values())
    assert sequences
    lengths = {len(seq) for seq in sequences}
    assert len(lengths) == 1
    if expected_length is not None:
        assert lengths == {expected_length}

    for sequence in sequences:
        assert sequence
        assert set(sequence).issubset(PROTEIN_ALPHABET | {"-"})
        assert any(char in PROTEIN_ALPHABET for char in sequence)


class TestRateVariationIntegration:
    """End-to-end tests for gamma rate variation feature."""
    
    def test_complete_simulation_with_rate_variation(self):
        """Test complete simulation with gamma rate variation."""
        config = SimulationConfig(
            tree="(A:0.1,B:0.1);",
            root_length=30,
            insertion_rate=0.05,
            deletion_rate=0.05,
            zipf_alpha=1.7,
            truncation=50,
            sequence_type="protein",
            enable_substitutions=True,
            substitution_algorithm="matrix",
            substitution_rate=1.0,
            substitution_model="jtt",
            # Rate variation parameters
            enable_substitution_rate_variation=True,
            gamma_alpha=0.5,
            gamma_categories=4,
            random_seed=12345
        )
        
        # Run simulation
        simulator = Simulator(config)
        msa = simulator.run_simulation()
        
        _assert_protein_alignment(msa, expected_taxa={"A", "B"})
    
    def test_gillespie_algorithm_with_rate_variation(self):
        """Test Gillespie algorithm with rate variation."""
        config = SimulationConfig(
            tree="(A:0.05,B:0.05);",
            root_length=25,
            insertion_rate=0.02,
            deletion_rate=0.02,
            zipf_alpha=1.7,
            truncation=50,
            sequence_type="protein",
            enable_substitutions=True,
            substitution_algorithm="gillespie",
            substitution_rate=1.0,
            substitution_model="jtt",
            # Rate variation parameters
            enable_substitution_rate_variation=True,
            gamma_alpha=1.0,
            gamma_categories=8,
            random_seed=54321
        )
        
        # Run simulation
        simulator = Simulator(config)
        msa = simulator.run_simulation()
        
        _assert_protein_alignment(msa, expected_taxa={"A", "B"})
    
    def test_reproducibility_with_rate_variation(self):
        """Test that rate variation produces reproducible results."""
        # Run simulation twice with same seed
        results = []
        for _ in range(2):
            config = SimulationConfig(
                tree="(A:0.1,B:0.1);",
                root_length=20,
                insertion_rate=0.1,
                deletion_rate=0.1,
                zipf_alpha=1.7,
                truncation=50,
                sequence_type="protein",
                enable_substitutions=True,
                substitution_algorithm="matrix",
                substitution_rate=2.0,
                substitution_model="jtt",
                enable_substitution_rate_variation=True,
                gamma_alpha=0.5,
                gamma_categories=4,
                random_seed=98765,
            )
            simulator = Simulator(config)
            msa = simulator.run_simulation()
            results.append(msa.to_fasta())
        
        # Results should be identical
        assert results[0] == results[1], "Rate variation simulations not reproducible"
    
    def test_different_gamma_parameters(self):
        """Test simulation with different gamma parameters."""
        test_cases = [
            (0.2, 4),  # High variance
            (2.0, 4),  # Low variance
            (0.5, 2),  # Few categories
            (0.5, 8),  # Many categories
        ]
        
        for gamma_alpha, gamma_categories in test_cases:
            config = SimulationConfig(
                tree="(A:0.05,B:0.05);",
                root_length=15,
                insertion_rate=0.05,
                deletion_rate=0.05,
                zipf_alpha=1.7,
                truncation=50,
                sequence_type="protein",
                enable_substitutions=True,
                substitution_algorithm="matrix",
                substitution_rate=1.0,
                substitution_model="jtt",
                enable_substitution_rate_variation=True,
                gamma_alpha=gamma_alpha,
                gamma_categories=gamma_categories,
                random_seed=11111,
            )
            
            # Should not raise exceptions
            simulator = Simulator(config)
            msa = simulator.run_simulation()
            
            _assert_protein_alignment(msa, expected_taxa={"A", "B"})
    
    def test_rate_variation_vs_uniform_rates(self):
        """Compare rate variation to uniform rates."""
        # Simulation without rate variation
        config_uniform = SimulationConfig(
            tree="(A:0.2,B:0.2);",
            root_length=40,
            insertion_rate=0.1,
            deletion_rate=0.1,
            zipf_alpha=1.7,
            truncation=50,
            sequence_type="protein",
            enable_substitutions=True,
            substitution_algorithm="matrix",
            substitution_rate=1.0,
            substitution_model="jtt",
            random_seed=33333,
        )
        simulator_uniform = Simulator(config_uniform)
        msa_uniform = simulator_uniform.run_simulation()
        
        # Simulation with rate variation
        config_varied = SimulationConfig(
            tree="(A:0.2,B:0.2);",
            root_length=40,
            insertion_rate=0.1,
            deletion_rate=0.1,
            zipf_alpha=1.7,
            truncation=50,
            sequence_type="protein",
            enable_substitutions=True,
            substitution_algorithm="matrix",
            substitution_rate=1.0,
            substitution_model="jtt",
            random_seed=33333,
            enable_substitution_rate_variation=True,
            gamma_alpha=0.5,
            gamma_categories=4,
        )
        simulator_varied = Simulator(config_varied)
        msa_varied = simulator_varied.run_simulation()
        
        _assert_protein_alignment(msa_uniform, expected_taxa={"A", "B"})
        _assert_protein_alignment(msa_varied, expected_taxa={"A", "B"})
        
        # Sequences should be different (with high probability) due to rate heterogeneity
        uniform_fasta = msa_uniform.to_fasta()
        varied_fasta = msa_varied.to_fasta()
        
        assert uniform_fasta != varied_fasta
    
    def test_yang_validation_integration(self):
        """Test Yang validation works correctly in integration context."""
        # This should pass without exceptions
        assert validate_yang_reference_values() is True
        
        # Test with custom parameters
        assert validate_yang_reference_values(alpha=0.5, k=4, rtol=1e-3) is True
    
    def test_edge_cases(self):
        """Test edge cases for rate variation."""
        # Single category (should behave like uniform rates)
        config_single = SimulationConfig(
            tree="(A:0.1,B:0.1);",
            root_length=10,
            insertion_rate=0.05,
            deletion_rate=0.05,
            zipf_alpha=1.7,
            truncation=50,
            sequence_type="protein",
            enable_substitutions=True,
            substitution_algorithm="matrix",
            substitution_rate=1.0,
            substitution_model="jtt",
            enable_substitution_rate_variation=True,
            gamma_alpha=1.0,
            gamma_categories=1,  # Single category
            random_seed=77777
        )
        
        simulator = Simulator(config_single)
        msa = simulator.run_simulation()
        
        _assert_protein_alignment(msa, expected_taxa={"A", "B"})
    
    def test_config_validation_integration(self):
        """Test that config validation works for rate variation."""
        # Invalid: rate variation without substitutions
        with pytest.raises(ValueError, match="Rate variation requires enable_substitutions=True"):
            SimulationConfig(
                tree="(A:0.1,B:0.1);",
                root_length=10,
                sequence_type="protein",
                enable_substitutions=False,  # This is invalid
                enable_substitution_rate_variation=True,
                gamma_alpha=0.5,
                gamma_categories=4
            )
        
        # Invalid gamma_alpha
        with pytest.raises(ValueError, match="gamma_alpha must be in range"):
            SimulationConfig(
                tree="(A:0.1,B:0.1);",
                root_length=10,
                sequence_type="protein",
                enable_substitutions=True,
                enable_substitution_rate_variation=True,
                gamma_alpha=0.0,  # Invalid
                gamma_categories=4
            )
        
        # Invalid gamma_categories
        with pytest.raises(ValueError, match="gamma_categories must be in range"):
            SimulationConfig(
                tree="(A:0.1,B:0.1);",
                root_length=10,
                sequence_type="protein",
                enable_substitutions=True,
                enable_substitution_rate_variation=True,
                gamma_alpha=0.5,
                gamma_categories=25  # Invalid (too high)
            )
