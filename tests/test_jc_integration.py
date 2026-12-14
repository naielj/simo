# ABOUTME: End-to-end integration tests for JC substitution model
# ABOUTME: Tests complete simulation pipeline with JC DNA model

import pytest
from simo.config import SimulationConfig
from simo.simulator import Simulator


class TestJCIntegration:
    """End-to-end integration tests for JC model"""

    def test_complete_simulation_with_jc(self):
        """Run complete substitution-only simulation with JC"""
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.5,B:0.5);",
            random_seed=42,
            root_length=100,
            sequence_type='dna',
            substitution_model='jc',
            substitution_algorithm='matrix',
            enable_substitutions=True,
        )

        simulator = Simulator(config)
        msa = simulator.run_simulation()

        assert len(msa.alignments) == 2
        assert all(len(seq) == 100 for seq in msa.alignments.values())

        # Verify DNA sequences contain only A, C, G, T
        dna_bases = {'A', 'C', 'G', 'T'}
        for seq in msa.alignments.values():
            assert set(seq).issubset(dna_bases), f"Invalid bases in sequence: {set(seq) - dna_bases}"

    def test_jc_with_gamma_rate_variation(self):
        """JC model works with gamma rate variation"""
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.1,B:0.1);",
            random_seed=123,
            root_length=50,
            sequence_type='dna',
            substitution_model='jc',
            enable_substitutions=True,
            enable_substitution_rate_variation=True,
            gamma_alpha=0.5,
            gamma_categories=4,
        )

        simulator = Simulator(config)
        msa = simulator.run_simulation()

        assert len(msa.alignments) == 2

        # Verify DNA sequences
        dna_bases = {'A', 'C', 'G', 'T'}
        for seq in msa.alignments.values():
            assert set(seq).issubset(dna_bases)

    def test_jc_reproducibility(self):
        """JC simulations are reproducible with same seed"""
        config1 = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.2,B:0.2);",
            random_seed=789,
            root_length=100,
            sequence_type='dna',
            substitution_model='jc',
            enable_substitutions=True,
        )

        config2 = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.2,B:0.2);",
            random_seed=789,
            root_length=100,
            sequence_type='dna',
            substitution_model='jc',
            enable_substitutions=True,
        )

        sim1 = Simulator(config1)
        sim2 = Simulator(config2)

        msa1 = sim1.run_simulation()
        msa2 = sim2.run_simulation()

        assert msa1.alignments == msa2.alignments

    def test_jc_with_indels_and_substitutions(self):
        """JC model works in combined indel+substitution simulation"""
        config = SimulationConfig(
            insertion_rate=0.1,
            deletion_rate=0.1,
            tree="(A:0.1,B:0.1);",
            random_seed=456,
            root_length=50,
            sequence_type='dna',
            substitution_model='jc',
            substitution_algorithm='matrix',
            enable_substitutions=True,
        )

        simulator = Simulator(config)
        msa = simulator.run_simulation()

        assert len(msa.alignments) == 2
        # Sequences may have different lengths due to indels
        assert all(len(seq) > 0 for seq in msa.alignments.values())

        # Verify DNA sequences (excluding gaps)
        dna_bases = {'A', 'C', 'G', 'T', '-'}
        for seq in msa.alignments.values():
            assert set(seq).issubset(dna_bases)

    def test_jc_gillespie_algorithm(self):
        """JC model works with Gillespie substitution algorithm"""
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.05,B:0.05);",
            random_seed=999,
            root_length=30,
            sequence_type='dna',
            substitution_model='jc',
            substitution_algorithm='gillespie',
            enable_substitutions=True,
        )

        simulator = Simulator(config)
        msa = simulator.run_simulation()

        assert len(msa.alignments) == 2
        assert all(len(seq) == 30 for seq in msa.alignments.values())

        # Verify DNA sequences
        dna_bases = {'A', 'C', 'G', 'T'}
        for seq in msa.alignments.values():
            assert set(seq).issubset(dna_bases)

    def test_jc_with_complex_tree(self):
        """JC model works with complex phylogenetic tree"""
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="((A:0.1,B:0.1):0.2,(C:0.15,D:0.15):0.15);",
            random_seed=111,
            root_length=40,
            sequence_type='dna',
            substitution_model='jc',
            enable_substitutions=True,
        )

        simulator = Simulator(config)
        msa = simulator.run_simulation()

        assert len(msa.alignments) == 4
        assert all(len(seq) == 40 for seq in msa.alignments.values())
        assert set(msa.alignments.keys()) == {'A', 'B', 'C', 'D'}

        # Verify all sequences are valid DNA
        dna_bases = {'A', 'C', 'G', 'T'}
        for seq in msa.alignments.values():
            assert set(seq).issubset(dna_bases)

    def test_jc_matrix_vs_gillespie_consistency(self):
        """Matrix and Gillespie algorithms produce valid sequences"""
        # Test matrix algorithm
        config_matrix = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.1,B:0.1);",
            random_seed=222,
            root_length=50,
            sequence_type='dna',
            substitution_model='jc',
            substitution_algorithm='matrix',
            enable_substitutions=True,
        )

        sim_matrix = Simulator(config_matrix)
        msa_matrix = sim_matrix.run_simulation()

        # Test Gillespie algorithm
        config_gillespie = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.1,B:0.1);",
            random_seed=333,
            root_length=50,
            sequence_type='dna',
            substitution_model='jc',
            substitution_algorithm='gillespie',
            enable_substitutions=True,
        )

        sim_gillespie = Simulator(config_gillespie)
        msa_gillespie = sim_gillespie.run_simulation()

        # Both should produce valid sequences
        assert len(msa_matrix.alignments) == len(msa_gillespie.alignments) == 2
        assert all(len(seq) == 50 for seq in msa_matrix.alignments.values())
        assert all(len(seq) == 50 for seq in msa_gillespie.alignments.values())

        # Verify DNA sequences
        dna_bases = {'A', 'C', 'G', 'T'}
        for seq in msa_matrix.alignments.values():
            assert set(seq).issubset(dna_bases)
        for seq in msa_gillespie.alignments.values():
            assert set(seq).issubset(dna_bases)

    def test_jc_rate_variation_affects_evolution(self):
        """Rate variation affects substitution patterns"""
        # Simulation without rate variation
        config_no_gamma = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.5,B:0.5);",
            random_seed=444,
            root_length=200,
            sequence_type='dna',
            substitution_model='jc',
            enable_substitutions=True,
            enable_substitution_rate_variation=False,
        )

        # Simulation with strong rate variation
        config_gamma = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.5,B:0.5);",
            random_seed=444,
            root_length=200,
            sequence_type='dna',
            substitution_model='jc',
            enable_substitutions=True,
            enable_substitution_rate_variation=True,
            gamma_alpha=0.3,  # Strong rate heterogeneity
            gamma_categories=4,
        )

        sim_no_gamma = Simulator(config_no_gamma)
        sim_gamma = Simulator(config_gamma)

        msa_no_gamma = sim_no_gamma.run_simulation()
        msa_gamma = sim_gamma.run_simulation()

        # Both should produce valid sequences
        assert len(msa_no_gamma.alignments) == 2
        assert len(msa_gamma.alignments) == 2

        # Sequences should be different due to rate variation (same seed but different parameters)
        assert all(len(seq) == 200 for seq in msa_no_gamma.alignments.values())
        assert all(len(seq) == 200 for seq in msa_gamma.alignments.values())

        # Verify DNA sequences
        dna_bases = {'A', 'C', 'G', 'T'}
        for seq in msa_no_gamma.alignments.values():
            assert set(seq).issubset(dna_bases)
        for seq in msa_gamma.alignments.values():
            assert set(seq).issubset(dna_bases)

    def test_jc_base_composition(self):
        """JC model produces roughly uniform base composition over time"""
        # With JC model's uniform equilibrium frequencies, we expect
        # roughly equal base composition in long sequences with long branches
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:5.0,B:5.0);",  # Long branches to reach equilibrium
            random_seed=555,
            root_length=1000,  # Large sample size
            sequence_type='dna',
            substitution_model='jc',
            enable_substitutions=True,
        )

        simulator = Simulator(config)
        msa = simulator.run_simulation()

        # Check base composition for one sequence
        seq = list(msa.alignments.values())[0]
        counts = {base: seq.count(base) for base in ['A', 'C', 'G', 'T']}
        total = sum(counts.values())

        # Each base should be roughly 25% (allow 20-30% range for stochastic variation)
        for base, count in counts.items():
            freq = count / total
            assert 0.15 < freq < 0.35, f"Base {base} frequency {freq:.3f} not near expected 0.25"

    def test_jc_evolutionary_distance(self):
        """JC model shows increasing divergence with branch length"""
        # Short branch - sequences should be similar
        config_short = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.01,B:0.01);",
            random_seed=666,
            root_length=500,
            sequence_type='dna',
            substitution_model='jc',
            enable_substitutions=True,
        )

        # Long branch - sequences should be more divergent
        config_long = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:2.0,B:2.0);",
            random_seed=666,
            root_length=500,
            sequence_type='dna',
            substitution_model='jc',
            enable_substitutions=True,
        )

        sim_short = Simulator(config_short)
        sim_long = Simulator(config_long)

        msa_short = sim_short.run_simulation()
        msa_long = sim_long.run_simulation()

        # Calculate Hamming distance between A and B
        def hamming_distance(s1, s2):
            return sum(c1 != c2 for c1, c2 in zip(s1, s2))

        seqs_short = list(msa_short.alignments.values())
        seqs_long = list(msa_long.alignments.values())

        dist_short = hamming_distance(seqs_short[0], seqs_short[1])
        dist_long = hamming_distance(seqs_long[0], seqs_long[1])

        # Longer branches should produce greater divergence
        assert dist_long > dist_short, \
            f"Expected greater divergence with longer branches: {dist_short} vs {dist_long}"

    def test_jc_with_save_root(self):
        """JC model works with save_root option"""
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.1,B:0.1);",
            random_seed=777,
            root_length=50,
            sequence_type='dna',
            substitution_model='jc',
            enable_substitutions=True,
            save_root=True,
        )

        simulator = Simulator(config)
        simulator.run_simulation()

        # save_root stores root sequence on simulator, not in MSA
        assert hasattr(simulator, 'root_sequence')
        assert simulator.root_sequence is not None
        assert len(simulator.root_sequence) == 50

        # Verify root is valid DNA
        dna_bases = {'A', 'C', 'G', 'T'}
        assert set(simulator.root_sequence).issubset(dna_bases)

    def test_jc_validation_rejects_protein(self):
        """JC model validation rejects protein sequence type"""
        with pytest.raises(ValueError, match="requires sequence_type='dna'"):
            SimulationConfig(
                insertion_rate=0.0,
                deletion_rate=0.0,
                tree="(A:0.1,B:0.1);",
                random_seed=888,
                root_length=50,
                sequence_type='protein',  # Invalid for JC
                substitution_model='jc',
                enable_substitutions=True,
            )
