"""Audit: numerical edge case verification.

Tests boundary conditions, extreme parameters, and numerical precision
for both indel evolution and substitution models.
"""
import pytest
import numpy as np

from simo.config import SimulationConfig
from simo.evolve import SequenceEvolver
from simo.sequence import Sequence, SuperSequence
from simo.substitution import SubstitutionEvolver
from simo.models.jtt import JTTModel
from simo.models.jc import JCModel
from simo.rate_variation import GammaRateVariation
from simo.simulator import Simulator


# ---------------------------------------------------------------------------
# Very small branch lengths
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestSmallBranchLengths:

    def test_indel_no_events_at_tiny_branch(self):
        """Branch length 1e-10 should produce zero indel events."""
        config = SimulationConfig(
            insertion_rate=1.0, deletion_rate=1.0,
            root_length=50, zipf_alpha=1.7, truncation=50,
        )
        rng = np.random.default_rng(seed=42)
        evolver = SequenceEvolver(config, rng)
        seq = SuperSequence.create_numeric(50)
        super_seq = SuperSequence.create_numeric(50)

        result = evolver.evolve_branch(seq, 1e-10, super_seq)
        assert result.data == list(range(50)), "Sequence changed at t=1e-10"

    def test_substitution_no_changes_at_tiny_branch(self):
        """Branch length 1e-10 should produce no substitutions."""
        model = JTTModel()
        config = SimulationConfig(root_length=100, substitution_algorithm="matrix")
        rng = np.random.default_rng(seed=42)
        evolver = SubstitutionEvolver(model, config, rng)

        root = [0] * 100
        evolved = evolver.evolve_branch(root, 1e-10)
        assert evolved == root, "Substitutions occurred at t=1e-10"

    @pytest.mark.parametrize("t", [1e-10, 1e-8, 1e-6])
    def test_p_t_near_identity(self, t):
        """P(t) should be close to identity for very small t."""
        model = JTTModel()
        P = model.transition_probability(t)
        I = np.eye(20)
        np.testing.assert_allclose(P, I, atol=1e-5,
            err_msg=f"P(t={t}) not close to identity")


# ---------------------------------------------------------------------------
# Very large branch lengths
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestLargeBranchLengths:

    def test_substitution_valid_output_at_large_t(self):
        """Large branch length should produce valid amino acids."""
        model = JTTModel()
        config = SimulationConfig(root_length=100, substitution_algorithm="matrix")
        rng = np.random.default_rng(seed=42)
        evolver = SubstitutionEvolver(model, config, rng)

        root = [0] * 100
        evolved = evolver.evolve_branch(root, 100.0)
        assert all(0 <= aa < 20 for aa in evolved), "Invalid amino acid index"

    def test_jc_equilibrium_at_large_t(self):
        """JC model at large t should approach 0.25 for all nucleotides."""
        model = JCModel()
        P = model.transition_probability(100.0)
        expected = np.full((4, 4), 0.25)
        np.testing.assert_allclose(P, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# Short sequences (L=1, 2, 3)
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestShortSequences:

    @pytest.mark.parametrize("root_length", [1, 2, 3])
    def test_indel_evolution_no_crash(self, root_length):
        """Indel evolution on very short sequences should not crash."""
        config = SimulationConfig(
            insertion_rate=0.5, deletion_rate=0.5,
            root_length=root_length, zipf_alpha=2.0, truncation=3,
        )
        rng = np.random.default_rng(seed=42)
        evolver = SequenceEvolver(config, rng)
        seq = SuperSequence.create_numeric(root_length)
        super_seq = SuperSequence.create_numeric(root_length)

        result = evolver.evolve_branch(seq, 0.1, super_seq)
        assert len(result) >= 0

    @pytest.mark.parametrize("root_length", [1, 2, 3])
    def test_substitution_on_short_sequence(self, root_length):
        """Substitution on very short sequences should not crash."""
        model = JTTModel()
        config = SimulationConfig(
            root_length=root_length, substitution_algorithm="matrix",
        )
        rng = np.random.default_rng(seed=42)
        evolver = SubstitutionEvolver(model, config, rng)

        root = list(range(min(root_length, 20)))
        evolved = evolver.evolve_branch(root, 0.5)
        assert len(evolved) == len(root)
        assert all(0 <= aa < 20 for aa in evolved)

    @pytest.mark.parametrize("root_length", [2, 3])
    def test_full_pipeline_short_sequence(self, root_length):
        """Full 3-phase simulation with short sequences should complete."""
        config = SimulationConfig(
            root_length=root_length,
            tree="(A:0.1,B:0.1);",
            insertion_rate=0.1, deletion_rate=0.1,
            zipf_alpha=2.0, truncation=3,
            enable_substitutions=True,
            substitution_model="jtt",
            sequence_type="protein",
            random_seed=42,
        )
        sim = Simulator(config)
        msa = sim.run_simulation()
        assert "A" in msa.alignments
        assert "B" in msa.alignments
        for seq in msa.alignments.values():
            assert len(seq) > 0
            assert all(c.isalpha() or c == '-' for c in seq)


# ---------------------------------------------------------------------------
# High indel rates
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestHighIndelRates:

    def test_high_rates_terminates(self):
        """Very high indel rates with short branch should terminate."""
        config = SimulationConfig(
            insertion_rate=50.0, deletion_rate=50.0,
            root_length=100, zipf_alpha=2.0, truncation=5,
        )
        rng = np.random.default_rng(seed=42)
        evolver = SequenceEvolver(config, rng)
        seq = SuperSequence.create_numeric(100)
        super_seq = SuperSequence.create_numeric(100)

        result = evolver.evolve_branch(seq, 0.01, super_seq)
        assert len(result) >= 0  # just verify it terminates

    def test_overflow_detected(self):
        """Position overflow should raise ValueError, not wrap silently."""
        config = SimulationConfig(
            insertion_rate=100.0, deletion_rate=0.0,
            root_length=10, zipf_alpha=2.0, truncation=50,
            # Force uint8 dtype to trigger overflow quickly
        )
        # Override dtype to uint8 for this test
        config.dtype = np.uint8
        rng = np.random.default_rng(seed=42)
        evolver = SequenceEvolver(config, rng)
        seq = SuperSequence.create_numeric(10, dtype=np.uint8)
        super_seq = SuperSequence.create_numeric(10, dtype=np.uint8)

        with pytest.raises(ValueError, match="overflow"):
            evolver.evolve_branch(seq, 1.0, super_seq)


# ---------------------------------------------------------------------------
# Extreme gamma alpha values
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestExtremeGammaAlpha:

    def test_small_alpha_valid_categories(self):
        """Very small alpha (high rate variation) should produce valid rates."""
        gamma = GammaRateVariation(alpha=0.1, k=4)
        rates = gamma.rate_categories
        assert len(rates) == 4
        assert all(r > 0 for r in rates)
        np.testing.assert_allclose(np.mean(rates), 1.0, atol=0.01)

    def test_large_alpha_minimal_variation(self):
        """Very large alpha should produce rates closer to 1.0 than small alpha."""
        gamma_large = GammaRateVariation(alpha=100.0, k=4)
        gamma_small = GammaRateVariation(alpha=0.5, k=4)
        rates_large = gamma_large.rate_categories
        rates_small = gamma_small.rate_categories
        assert len(rates_large) == 4
        # Variance of rate categories should decrease with increasing alpha
        var_large = np.var(rates_large)
        var_small = np.var(rates_small)
        assert var_large < var_small, (
            f"Large alpha variance ({var_large:.4f}) should be less than "
            f"small alpha variance ({var_small:.4f})"
        )
        # At alpha=100, all rates should at least be within [0.8, 1.2]
        for r in rates_large:
            assert 0.8 < r < 1.2, (
                f"Rate {r} outside [0.8, 1.2] for alpha=100")

    def test_rate_categories_mean_one(self):
        """Rate category mean should always be 1.0 after normalization."""
        for alpha in [0.1, 0.5, 1.0, 5.0, 50.0]:
            gamma = GammaRateVariation(alpha=alpha, k=4)
            np.testing.assert_allclose(
                np.mean(gamma.rate_categories), 1.0, atol=0.01,
                err_msg=f"Mean rate != 1.0 for alpha={alpha}")


# ---------------------------------------------------------------------------
# P(t) sampling precision
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestSamplingPrecision:

    def test_no_out_of_range_indices(self):
        """Matrix-based sampling should never produce out-of-range indices."""
        model = JTTModel()
        config = SimulationConfig(root_length=1000, substitution_algorithm="matrix")
        rng = np.random.default_rng(seed=42)
        evolver = SubstitutionEvolver(model, config, rng)

        root = rng.choice(20, size=1000).tolist()
        for t in [0.001, 0.1, 1.0, 10.0]:
            evolved = evolver.evolve_branch(root, t)
            assert all(0 <= aa < 20 for aa in evolved), (
                f"Out-of-range index at t={t}: {[aa for aa in evolved if aa >= 20]}")

    def test_jc_no_out_of_range_indices(self):
        """JC model should never produce out-of-range nucleotide indices."""
        model = JCModel()
        config = SimulationConfig(
            root_length=1000, substitution_algorithm="matrix",
            sequence_type="dna",
        )
        rng = np.random.default_rng(seed=42)
        evolver = SubstitutionEvolver(model, config, rng)

        root = rng.choice(4, size=1000).tolist()
        for t in [0.001, 0.1, 1.0, 10.0]:
            evolved = evolver.evolve_branch(root, t)
            assert all(0 <= nt < 4 for nt in evolved), (
                f"Out-of-range nucleotide at t={t}")


# ---------------------------------------------------------------------------
# Empty sequence insertion (document current behavior)
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestEmptySequenceInsertion:
    """Insertions must work after a sequence is fully deleted."""

    def test_insertion_on_empty_sequence_recovers(self):
        """_handle_insertion on an empty branch sequence should add positions."""
        config = SimulationConfig(
            insertion_rate=10.0, deletion_rate=0.0,
            root_length=5, zipf_alpha=2.0, truncation=3,
        )
        rng = np.random.default_rng(seed=42)
        evolver = SequenceEvolver(config, rng)

        # Simulate post-deletion state: branch sequence is empty,
        # super_sequence retains the original root positions.
        seq = Sequence([])
        super_seq = SuperSequence(list(range(5)))

        old_max = super_seq.max_position
        evolver._handle_insertion(seq, super_seq)

        assert len(seq) > 0, "Insertion on empty sequence was silently skipped"
        # New positions should start above the existing max
        assert all(p > old_max for p in seq.data)
        assert len(super_seq) > 5, "Super sequence should have grown"

    def test_evolve_branch_recovers_from_full_deletion(self):
        """evolve_branch with aggressive deletion then insertion should
        terminate without error, even if the sequence reaches length 0
        mid-evolution."""
        config = SimulationConfig(
            insertion_rate=5.0, deletion_rate=5.0,
            root_length=5, zipf_alpha=1.5, truncation=5,
        )
        rng = np.random.default_rng(seed=99)
        evolver = SequenceEvolver(config, rng)
        seq = SuperSequence.create_numeric(5)
        super_seq = SuperSequence.create_numeric(5)

        # Should complete without raising
        result = evolver.evolve_branch(seq, 2.0, super_seq)
        assert len(result) >= 0
