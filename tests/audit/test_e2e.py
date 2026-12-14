"""Audit: end-to-end pipeline validation for DNA and protein simulation.

Verifies that full simulation pipelines produce valid output, are
reproducible across runs, and converge to equilibrium at long branches.
"""
import pytest
import numpy as np

from simo.config import SimulationConfig
from simo.simulator import Simulator
from simo.alphabet import DNA_ALPHABET, PROTEIN_ALPHABET


VALID_DNA = set(DNA_ALPHABET) | {'-'}
VALID_PROTEIN = set(PROTEIN_ALPHABET) | {'-'}


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _run_simulation(config: SimulationConfig):
    """Run a single simulation and return the MSA."""
    sim = Simulator(config)
    return sim.run_simulation()


# ---------------------------------------------------------------------------
# DNA pipeline (JC model)
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestDNAPipeline:

    def _dna_config(self, **overrides):
        defaults = dict(
            root_length=200,
            tree="((A:0.3,B:0.3):0.2,(C:0.4,D:0.4):0.1);",
            insertion_rate=0.05, deletion_rate=0.05,
            zipf_alpha=1.8, truncation=10,
            enable_substitutions=True,
            substitution_model="jc",
            sequence_type="dna",
            random_seed=42,
        )
        defaults.update(overrides)
        return SimulationConfig(**defaults)

    def test_valid_taxa(self):
        """Output should contain exactly the expected leaf taxa."""
        config = self._dna_config()
        msa = _run_simulation(config)
        assert set(msa.alignments.keys()) == {"A", "B", "C", "D"}

    def test_valid_characters(self):
        """All characters should be valid DNA or gap."""
        config = self._dna_config()
        msa = _run_simulation(config)
        for name, seq in msa.alignments.items():
            invalid = [c for c in seq if c not in VALID_DNA]
            assert not invalid, (
                f"Taxon {name} has invalid characters: {invalid[:5]}")

    def test_consistent_alignment_length(self):
        """All sequences in MSA should have equal length."""
        config = self._dna_config()
        msa = _run_simulation(config)
        lengths = {len(seq) for seq in msa.alignments.values()}
        assert len(lengths) == 1, f"Inconsistent lengths: {lengths}"

    def test_no_all_gap_columns(self):
        """After gap removal, no column should be entirely gaps."""
        config = self._dna_config()
        msa = _run_simulation(config)
        seqs = list(msa.alignments.values())
        n_cols = len(seqs[0])
        for col in range(n_cols):
            column = [s[col] for s in seqs]
            assert not all(c == '-' for c in column), (
                f"All-gap column at position {col}")


# ---------------------------------------------------------------------------
# Protein pipeline (JTT, LG, WAG)
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestProteinPipeline:

    @pytest.fixture(params=["jtt", "lg", "wag"], ids=["JTT", "LG", "WAG"])
    def protein_config(self, request):
        return SimulationConfig(
            root_length=200,
            tree="((A:0.3,B:0.3):0.2,C:0.5);",
            insertion_rate=0.05, deletion_rate=0.05,
            zipf_alpha=1.8, truncation=10,
            enable_substitutions=True,
            substitution_model=request.param,
            sequence_type="protein",
            random_seed=42,
        )

    def test_valid_taxa(self, protein_config):
        """Output should contain expected leaf taxa."""
        msa = _run_simulation(protein_config)
        assert set(msa.alignments.keys()) == {"A", "B", "C"}

    def test_valid_characters(self, protein_config):
        """All characters should be valid amino acids or gap."""
        msa = _run_simulation(protein_config)
        for name, seq in msa.alignments.items():
            invalid = [c for c in seq if c not in VALID_PROTEIN]
            assert not invalid, (
                f"Taxon {name} has invalid characters: {invalid[:5]}")

    def test_consistent_alignment_length(self, protein_config):
        """All sequences should have equal length."""
        msa = _run_simulation(protein_config)
        lengths = {len(seq) for seq in msa.alignments.values()}
        assert len(lengths) == 1


# ---------------------------------------------------------------------------
# Reproducibility: same seed -> identical output
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestReproducibility:

    @pytest.mark.parametrize("algorithm", ["matrix", "gillespie"])
    def test_seed_determinism(self, algorithm):
        """Same seed should produce identical MSA."""
        config = SimulationConfig(
            root_length=100,
            tree="(A:0.5,B:0.5);",
            insertion_rate=0.1, deletion_rate=0.1,
            zipf_alpha=1.8, truncation=10,
            enable_substitutions=True,
            substitution_model="jtt",
            substitution_algorithm=algorithm,
            sequence_type="protein",
            random_seed=123,
        )
        msa1 = _run_simulation(config)
        msa2 = _run_simulation(config)

        assert msa1.alignments.keys() == msa2.alignments.keys()
        for taxon in msa1.alignments:
            assert msa1.alignments[taxon] == msa2.alignments[taxon], (
                f"Taxon {taxon} differs between runs with same seed")

    def test_different_seeds_differ(self):
        """Different seeds should (almost certainly) produce different MSA."""
        base = dict(
            root_length=100,
            tree="(A:0.5,B:0.5);",
            insertion_rate=0.1, deletion_rate=0.1,
            zipf_alpha=1.8, truncation=10,
            enable_substitutions=True,
            substitution_model="jtt",
            sequence_type="protein",
        )
        msa1 = _run_simulation(SimulationConfig(**base, random_seed=1))
        msa2 = _run_simulation(SimulationConfig(**base, random_seed=2))

        # At least one taxon should differ
        any_diff = any(
            msa1.alignments[t] != msa2.alignments[t]
            for t in msa1.alignments
        )
        assert any_diff, "Different seeds produced identical output"


# ---------------------------------------------------------------------------
# Equilibrium convergence at long branches
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestEquilibriumConvergence:
    """Long branches should push leaf frequencies toward model equilibrium."""

    def test_jc_long_branch_frequencies(self):
        """JC at t=10 should produce ~25% each nucleotide."""
        config = SimulationConfig(
            root_length=5000,
            tree="(A:10.0,B:10.0);",
            insertion_rate=0.0, deletion_rate=0.0,
            zipf_alpha=2.0, truncation=5,
            enable_substitutions=True,
            substitution_model="jc",
            sequence_type="dna",
            random_seed=42,
        )
        msa = _run_simulation(config)
        seq = msa.alignments["A"]

        # Count nucleotide frequencies (exclude gaps)
        non_gap = [c for c in seq if c != '-']
        n = len(non_gap)
        assert n > 0

        for nt in ['A', 'C', 'G', 'T']:
            freq = non_gap.count(nt) / n
            # 4-sigma tolerance: sqrt(0.25 * 0.75 / n)
            std = np.sqrt(0.25 * 0.75 / n)
            assert abs(freq - 0.25) < 4 * std, (
                f"{nt} frequency {freq:.3f} deviates from 0.25 "
                f"(4*sigma = {4*std:.4f})")

    def test_jtt_long_branch_no_dominant_residue(self):
        """JTT at long branch: no single amino acid should dominate >20%."""
        config = SimulationConfig(
            root_length=5000,
            tree="(A:20.0,B:20.0);",
            insertion_rate=0.0, deletion_rate=0.0,
            zipf_alpha=2.0, truncation=5,
            enable_substitutions=True,
            substitution_model="jtt",
            sequence_type="protein",
            random_seed=42,
        )
        msa = _run_simulation(config)
        seq = msa.alignments["A"]

        non_gap = [c for c in seq if c != '-']
        n = len(non_gap)
        assert n > 0

        for aa in PROTEIN_ALPHABET:
            freq = non_gap.count(aa) / n
            # JTT equilibrium: most frequent AA (Leu) is ~9%.
            # At t=20, frequencies should be near equilibrium.
            # No single AA should exceed 20% (generous bound).
            assert freq < 0.20, (
                f"Amino acid {aa} has frequency {freq:.3f}, "
                f"suggesting non-equilibrium distribution")


# ---------------------------------------------------------------------------
# Three-phase vs unified: both produce valid output
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestThreePhaseVsUnified:
    """Both evolution modes should produce structurally valid output."""

    @pytest.mark.parametrize("mode", ["three_phase", "unified"])
    def test_valid_output(self, mode):
        """Both modes should produce valid protein MSA."""
        config = SimulationConfig(
            root_length=100,
            tree="(A:0.3,B:0.3);",
            insertion_rate=0.1, deletion_rate=0.1,
            zipf_alpha=1.8, truncation=10,
            enable_substitutions=True,
            substitution_model="jtt",
            sequence_type="protein",
            evolution_mode=mode,
            random_seed=42,
        )
        msa = _run_simulation(config)

        assert set(msa.alignments.keys()) == {"A", "B"}
        lengths = {len(seq) for seq in msa.alignments.values()}
        assert len(lengths) == 1

        for seq in msa.alignments.values():
            invalid = [c for c in seq if c not in VALID_PROTEIN]
            assert not invalid, f"Invalid characters in {mode}: {invalid[:5]}"

    @pytest.mark.parametrize("mode", ["three_phase", "unified"])
    def test_indel_only_valid(self, mode):
        """Both modes should produce valid output without substitutions."""
        config = SimulationConfig(
            root_length=100,
            tree="(A:0.3,B:0.3);",
            insertion_rate=0.1, deletion_rate=0.1,
            zipf_alpha=1.8, truncation=10,
            enable_substitutions=False,
            evolution_mode=mode,
            random_seed=42,
        )
        msa = _run_simulation(config)

        assert set(msa.alignments.keys()) == {"A", "B"}
        for seq in msa.alignments.values():
            # Without substitutions, output is numeric strings or gap
            assert len(seq) > 0
