# ABOUTME: Unit tests for UnifiedPhase.
# ABOUTME: Tests tree traversal, MSA generation, and end-to-end simulation.

import numpy as np
import pytest

from simo.config import SimulationConfig
from simo.phases.unified_phase import UnifiedPhase
from simo.sequence import SuperSequence
from simo.tree import tree_from_newick_format
from simo.unified.sequence import EvolvingSequence


@pytest.fixture
def protein_config() -> SimulationConfig:
    """Create a config for protein simulation."""
    return SimulationConfig(
        insertion_rate=0.1,
        deletion_rate=0.1,
        zipf_alpha=1.7,
        truncation=10,
        root_length=50,
        tree="(A:0.1,B:0.1);",
        sequence_type="protein",
        substitution_rate=1.0,
        enable_substitutions=True,
        substitution_model="jtt",
    )


@pytest.fixture
def indel_only_config() -> SimulationConfig:
    """Create a config for indel-only simulation."""
    return SimulationConfig(
        insertion_rate=0.1,
        deletion_rate=0.1,
        zipf_alpha=1.7,
        truncation=10,
        root_length=50,
        tree="(A:0.1,B:0.1);",
        sequence_type="string",
        substitution_rate=0.0,
        enable_substitutions=False,
    )


@pytest.fixture
def dna_indel_only_config() -> SimulationConfig:
    """Create a config for DNA indel-only simulation (no substitutions)."""
    return SimulationConfig(
        insertion_rate=0.1,
        deletion_rate=0.1,
        zipf_alpha=1.7,
        truncation=10,
        root_length=50,
        tree="(A:0.1,B:0.1);",
        sequence_type="dna",
        substitution_rate=0.0,
        enable_substitutions=False,
    )


@pytest.fixture
def rng() -> np.random.Generator:
    """Create a seeded RNG."""
    return np.random.default_rng(seed=42)


class TestUnifiedPhaseInit:
    """Tests for UnifiedPhase initialization."""

    def test_init_with_config(
        self, protein_config: SimulationConfig, rng: np.random.Generator
    ) -> None:
        """Test initialization with protein config."""
        phase = UnifiedPhase(protein_config, rng)

        assert phase._config is protein_config
        assert phase._model is not None

    def test_init_without_substitutions(
        self, indel_only_config: SimulationConfig, rng: np.random.Generator
    ) -> None:
        """Test initialization in indel-only mode."""
        phase = UnifiedPhase(indel_only_config, rng)

        assert phase._config is indel_only_config
        assert phase._model is None

    def test_init_validates_config(self, rng: np.random.Generator) -> None:
        """Test that None config raises ValueError."""
        with pytest.raises(ValueError, match="config"):
            UnifiedPhase(None, rng)

    def test_init_validates_rng(
        self, protein_config: SimulationConfig
    ) -> None:
        """Test that None rng raises ValueError."""
        with pytest.raises(ValueError, match="master_rng"):
            UnifiedPhase(protein_config, None)


class TestGenerateRootAminoAcids:
    """Tests for root amino acid generation."""

    def test_generates_correct_length(
        self, protein_config: SimulationConfig, rng: np.random.Generator
    ) -> None:
        """Test that generated root has correct length."""
        phase = UnifiedPhase(protein_config, rng)
        root = phase.generate_root_amino_acids(100)

        assert len(root) == 100

    def test_generates_valid_indices(
        self, protein_config: SimulationConfig, rng: np.random.Generator
    ) -> None:
        """Test that generated indices are valid amino acids."""
        phase = UnifiedPhase(protein_config, rng)
        root = phase.generate_root_amino_acids(100)

        assert all(0 <= aa < 20 for aa in root)

    def test_validates_length(
        self, protein_config: SimulationConfig, rng: np.random.Generator
    ) -> None:
        """Test that non-positive length raises ValueError."""
        phase = UnifiedPhase(protein_config, rng)

        with pytest.raises(ValueError, match="positive"):
            phase.generate_root_amino_acids(0)

        with pytest.raises(ValueError, match="positive"):
            phase.generate_root_amino_acids(-1)

    def test_dna_indel_only_generates_valid_indices(
        self, dna_indel_only_config: SimulationConfig, rng: np.random.Generator
    ) -> None:
        """DNA indel-only should not generate invalid nucleotide indices."""
        phase = UnifiedPhase(dna_indel_only_config, rng)
        root = phase.generate_root_amino_acids(200)

        assert all(0 <= base < 4 for base in root)


class TestCreateEvolver:
    """Tests for evolver creation."""

    def test_creates_evolver(
        self, protein_config: SimulationConfig, rng: np.random.Generator
    ) -> None:
        """Test that create_evolver returns a UnifiedGillespieEvolver."""
        phase = UnifiedPhase(protein_config, rng)
        evolver = phase.create_evolver(rng)

        from simo.unified.evolver import UnifiedGillespieEvolver

        assert isinstance(evolver, UnifiedGillespieEvolver)


class TestSimulateTree:
    """Tests for tree simulation."""

    def test_simulate_simple_tree(
        self, protein_config: SimulationConfig, rng: np.random.Generator
    ) -> None:
        """Test simulation on a simple two-leaf tree."""
        phase = UnifiedPhase(protein_config, rng)
        tree = tree_from_newick_format("(A:0.1,B:0.1);")
        super_sequence = SuperSequence.create_numeric(50)
        evolver = phase.create_evolver(rng)
        root_aas = phase.generate_root_amino_acids(50)

        phase.simulate_tree(tree, super_sequence, evolver, root_aas)

        # Check that tree has sequences at leaves
        assert tree.root is not None
        assert len(tree.root.children) == 2

        for child in tree.root.children:
            assert child.sequence is not None
            assert isinstance(child.sequence, EvolvingSequence)

    def test_simulate_validates_tree(
        self, protein_config: SimulationConfig, rng: np.random.Generator
    ) -> None:
        """Test that tree without root raises ValueError."""
        from simo.tree import Node, Tree

        phase = UnifiedPhase(protein_config, rng)
        # Create a tree and then set root to None to bypass Tree's validation
        tree = Tree(Node("temp"))
        tree.root = None  # Manually set to None
        super_sequence = SuperSequence.create_numeric(50)
        evolver = phase.create_evolver(rng)
        root_aas = phase.generate_root_amino_acids(50)

        with pytest.raises(ValueError, match="root"):
            phase.simulate_tree(tree, super_sequence, evolver, root_aas)

    def test_simulate_larger_tree(
        self, protein_config: SimulationConfig, rng: np.random.Generator
    ) -> None:
        """Test simulation on a larger tree."""
        phase = UnifiedPhase(protein_config, rng)
        tree = tree_from_newick_format("((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);")
        super_sequence = SuperSequence.create_numeric(50)
        evolver = phase.create_evolver(rng)
        root_aas = phase.generate_root_amino_acids(50)

        phase.simulate_tree(tree, super_sequence, evolver, root_aas)

        # Collect leaves
        leaves = []

        def collect(node):
            if not node.children:
                leaves.append(node)
            for child in node.children:
                collect(child)

        collect(tree.root)

        assert len(leaves) == 4
        for leaf in leaves:
            assert leaf.sequence is not None
            assert isinstance(leaf.sequence, EvolvingSequence)


class TestGenerateMsaDict:
    """Tests for MSA generation."""

    def test_generates_msa_for_simple_tree(
        self, protein_config: SimulationConfig, rng: np.random.Generator
    ) -> None:
        """Test MSA generation for a simple tree."""
        phase = UnifiedPhase(protein_config, rng)
        tree = tree_from_newick_format("(A:0.1,B:0.1);")
        super_sequence = SuperSequence.create_numeric(50)
        evolver = phase.create_evolver(rng)
        root_aas = phase.generate_root_amino_acids(50)

        phase.simulate_tree(tree, super_sequence, evolver, root_aas)
        msa = phase.generate_msa_dict(tree, super_sequence)

        assert "A" in msa
        assert "B" in msa
        assert len(msa["A"]) == len(super_sequence)
        assert len(msa["B"]) == len(super_sequence)

    def test_msa_contains_amino_acids_and_gaps(
        self, protein_config: SimulationConfig, rng: np.random.Generator
    ) -> None:
        """Test that MSA contains valid amino acid characters and gaps."""
        phase = UnifiedPhase(protein_config, rng)
        tree = tree_from_newick_format("(A:0.3,B:0.3);")  # Longer branches for more indels
        super_sequence = SuperSequence.create_numeric(50)
        evolver = phase.create_evolver(rng)
        root_aas = phase.generate_root_amino_acids(50)

        phase.simulate_tree(tree, super_sequence, evolver, root_aas)
        msa = phase.generate_msa_dict(tree, super_sequence)

        valid_chars = set("ACDEFGHIKLMNPQRSTVWY-")
        for name, seq in msa.items():
            assert all(c in valid_chars for c in seq), f"Invalid char in {name}: {seq}"

    def test_msa_same_length_for_all_sequences(
        self, protein_config: SimulationConfig, rng: np.random.Generator
    ) -> None:
        """Test that all MSA sequences have the same length."""
        phase = UnifiedPhase(protein_config, rng)
        tree = tree_from_newick_format("((A:0.1,B:0.1):0.1,C:0.2);")
        super_sequence = SuperSequence.create_numeric(50)
        evolver = phase.create_evolver(rng)
        root_aas = phase.generate_root_amino_acids(50)

        phase.simulate_tree(tree, super_sequence, evolver, root_aas)
        msa = phase.generate_msa_dict(tree, super_sequence)

        lengths = [len(seq) for seq in msa.values()]
        assert len(set(lengths)) == 1, f"Sequences have different lengths: {lengths}"


class TestIndelOnlyMode:
    """Tests for indel-only mode."""

    def test_indel_only_simulation(
        self, indel_only_config: SimulationConfig, rng: np.random.Generator
    ) -> None:
        """Test that indel-only mode works."""
        phase = UnifiedPhase(indel_only_config, rng)
        tree = tree_from_newick_format("(A:0.1,B:0.1);")
        super_sequence = SuperSequence.create_numeric(50)
        evolver = phase.create_evolver(rng)
        root_aas = np.zeros(50, dtype=np.int8)  # Placeholder AAs

        phase.simulate_tree(tree, super_sequence, evolver, root_aas)
        msa = phase.generate_msa_dict(tree, super_sequence)

        assert "A" in msa
        assert "B" in msa

    def test_dna_indel_only_simulation_outputs_valid_bases(
        self, dna_indel_only_config: SimulationConfig, rng: np.random.Generator
    ) -> None:
        """DNA indel-only unified mode should produce A/C/G/T and gaps."""
        phase = UnifiedPhase(dna_indel_only_config, rng)
        tree = tree_from_newick_format("(A:0.1,B:0.1);")
        super_sequence = SuperSequence.create_numeric(50)
        evolver = phase.create_evolver(rng)
        root_bases = phase.generate_root_amino_acids(50)

        phase.simulate_tree(tree, super_sequence, evolver, root_bases)
        msa = phase.generate_msa_dict(tree, super_sequence)

        valid_chars = set("ACGT-")
        for name, seq in msa.items():
            assert all(c in valid_chars for c in seq), f"Invalid char in {name}: {seq}"


class TestEndToEnd:
    """End-to-end integration tests."""

    def test_full_simulation_protein(
        self, protein_config: SimulationConfig
    ) -> None:
        """Test a full protein simulation end-to-end."""
        rng = np.random.default_rng(seed=12345)
        phase = UnifiedPhase(protein_config, rng)
        tree = tree_from_newick_format("((A:0.2,B:0.2):0.1,(C:0.2,D:0.2):0.1);")
        super_sequence = SuperSequence.create_numeric(100)
        evolver = phase.create_evolver(rng)
        root_aas = phase.generate_root_amino_acids(100)

        phase.simulate_tree(tree, super_sequence, evolver, root_aas)
        msa = phase.generate_msa_dict(tree, super_sequence)

        # Verify we got sequences for all leaves
        assert set(msa.keys()) == {"A", "B", "C", "D"}

        # Verify all sequences have the same length (alignment length)
        lengths = [len(seq) for seq in msa.values()]
        assert len(set(lengths)) == 1

        # Verify sequences contain valid characters
        valid_chars = set("ACDEFGHIKLMNPQRSTVWY-")
        for name, seq in msa.items():
            assert all(c in valid_chars for c in seq)

    def test_reproducibility(self, protein_config: SimulationConfig) -> None:
        """Test that same seed produces same results."""
        def run_simulation(seed: int):
            rng = np.random.default_rng(seed=seed)
            phase = UnifiedPhase(protein_config, rng)
            tree = tree_from_newick_format("(A:0.1,B:0.1);")
            super_sequence = SuperSequence.create_numeric(50)
            evolver = phase.create_evolver(rng)
            root_aas = phase.generate_root_amino_acids(50)
            phase.simulate_tree(tree, super_sequence, evolver, root_aas)
            return phase.generate_msa_dict(tree, super_sequence)

        msa1 = run_simulation(42)
        msa2 = run_simulation(42)

        assert msa1 == msa2


