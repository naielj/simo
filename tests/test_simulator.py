# ABOUTME: Comprehensive test suite for simulator.py
# ABOUTME: Integration tests for end-to-end simulation functionality

import logging

import numpy as np
import pytest

from simo.config import SimulationConfig
from simo.msa import MSA
from simo.phases import IndelPhase, SubstitutionPhase
from simo.simulator import Simulator
from simo.tree import Node, Tree


@pytest.fixture
def basic_config():
    """Basic configuration for simple tree simulations"""
    return SimulationConfig(
        insertion_rate=0.1,
        deletion_rate=0.1,
        zipf_alpha=1.7,
        truncation=50,
        tree="(A:0.5,B:0.5);",
        random_seed=42,
        root_length=100
    )


@pytest.fixture
def complex_config():
    """Complex configuration with 4-leaf tree"""
    return SimulationConfig(
        insertion_rate=0.1,
        deletion_rate=0.1,
        zipf_alpha=1.7,
        truncation=50,
        tree="((A:0.1,B:0.2):0.5,(C:0.3,D:0.4):0.6);",
        random_seed=42,
        root_length=100
    )


@pytest.fixture
def protein_config():
    """Configuration enabling substitutions for protein sequences."""
    return SimulationConfig(
        insertion_rate=0.1,
        deletion_rate=0.1,
        zipf_alpha=1.7,
        truncation=50,
        tree="(A:0.3,B:0.2);",
        random_seed=123,
        root_length=80,
        sequence_type="protein",
        enable_substitutions=True,
        substitution_rate=1.0,
    )


def collect_leaf_sequences(tree: Tree):
    """Helper to collect leaf sequences from a tree."""
    leaves = {}

    def _rec(node: Node):
        if not node.children:
            leaves[node.name] = node.sequence
        for child in node.children:
            _rec(child)

    if tree.root is not None:
        _rec(tree.root)
    return leaves


@pytest.fixture
def simulator(basic_config):
    """Basic simulator instance"""
    return Simulator(basic_config)


class TestSimulatorInitialization:
    """Test simulator initialization and setup"""
    
    def test_basic_initialization(self, basic_config):
        """Test basic simulator initialization"""
        simulator = Simulator(basic_config)
        assert simulator.config == basic_config
        assert len(simulator.super_sequence) == basic_config.root_length
        assert simulator.tree is not None
        assert simulator.evolver is not None
        
    def test_initialization_with_file_tree(self, tmp_path):
        """Test initialization with tree from file"""
        tree_path = tmp_path / "test_tree.txt"
        tree_path.write_text("(A:0.5,B:0.5);")
        
        config = SimulationConfig(
            insertion_rate=0.1,
            deletion_rate=0.1,
            zipf_alpha=1.7,
            truncation=50,
            tree=str(tree_path),
            random_seed=42,
            root_length=100
        )
        
        simulator = Simulator(config)
        assert simulator.base_tree is not None
        assert len(simulator.base_tree.pre_order()) == 3  # root + 2 leaves

    def test_inline_tree_without_semicolon(self):
        """Inline Newick string without trailing semicolon should be normalized."""
        config = SimulationConfig(
            insertion_rate=0.1,
            deletion_rate=0.1,
            tree="(A:0.5,B:0.5)",
            random_seed=42,
            root_length=100,
        )
        simulator = Simulator(config)
        assert simulator.base_tree is not None
        assert len(simulator.base_tree.pre_order()) == 3

    def test_file_tree_without_semicolon(self, tmp_path):
        """Tree file without trailing semicolon should be normalized."""
        tree_path = tmp_path / "no_semicolon.txt"
        tree_path.write_text("(A:0.5,B:0.5)")

        config = SimulationConfig(
            insertion_rate=0.1,
            deletion_rate=0.1,
            tree=str(tree_path),
            random_seed=42,
            root_length=100,
        )
        simulator = Simulator(config)
        assert simulator.base_tree is not None
        assert len(simulator.base_tree.pre_order()) == 3

    def test_inline_tree_with_whitespace(self):
        """Inline Newick string with surrounding whitespace should be normalized."""
        config = SimulationConfig(
            insertion_rate=0.1,
            deletion_rate=0.1,
            tree="  (A:0.5,B:0.5);  ",
            random_seed=42,
            root_length=100,
        )
        simulator = Simulator(config)
        assert simulator.base_tree is not None

    @pytest.mark.parametrize(
        "tree_str,expected_distances",
        [
            ("(A:2.23863e-05,B:1E-3);", (2.23863e-05, 1e-3)),
            ("(A:1e+01,B:2.5e+0);", (10.0, 2.5)),
            ("(A:1.5E-10,B:3.2E+05);", (1.5e-10, 3.2e5)),
        ],
    )
    def test_scientific_notation_inline_string(
        self, tree_str: str, expected_distances: tuple[float, float]
    ) -> None:
        """Test scientific notation in inline tree strings (not files)."""
        config = SimulationConfig(
            insertion_rate=0.1,
            deletion_rate=0.1,
            tree=tree_str,
            root_length=100,
            random_seed=42,
        )
        simulator = Simulator(config)
        assert simulator.base_tree.root.children[0].distance_to_parent == pytest.approx(expected_distances[0])
        assert simulator.base_tree.root.children[1].distance_to_parent == pytest.approx(expected_distances[1])
        
    def test_initialization_with_invalid_tree(self):
        """Test initialization with structurally invalid tree string"""
        config = SimulationConfig(
            insertion_rate=0.1,
            deletion_rate=0.1,
            zipf_alpha=1.7,
            truncation=50,
            tree="(A:0.1,B#0.2)",
            random_seed=42,
            root_length=100,
        )

        with pytest.raises(ValueError, match="Failed to initialize tree:"):
            Simulator(config)
            
    def test_initialization_with_empty_tree(self):
        """Test initialization with empty tree string"""
        with pytest.raises(ValueError, match="Invalid Newick tree format"):
            SimulationConfig(
                insertion_rate=0.1,
                deletion_rate=0.1,
                zipf_alpha=1.7,
                truncation=50,
                tree="",
                random_seed=42,
                root_length=100
            )


class TestSingleSimulation:
    """Test single simulation functionality"""
    
    def test_run_simulation_basic(self, simulator):
        """Test running a single simulation with basic tree"""
        msa = simulator.run_simulation()
        
        assert isinstance(msa, MSA)
        assert len(msa.alignments) == 2  # Two sequences for basic tree
        assert 'A' in msa.alignments
        assert 'B' in msa.alignments
        
        # Check that alignment sequences are valid
        for seq in msa.alignments.values():
            assert isinstance(seq, list)
            assert all(isinstance(char, str) for char in seq)
            assert len(seq) > 0
            
    def test_run_simulation_complex_tree(self, complex_config):
        """Test simulation with complex tree structure"""
        simulator = Simulator(complex_config)
        msa = simulator.run_simulation()
        
        assert isinstance(msa, MSA)
        assert len(msa.alignments) == 4  # Four leaf nodes
        assert all(name in msa.alignments for name in ['A', 'B', 'C', 'D'])
        
    def test_sequence_evolution_occurs(self, simulator):
        """Test that sequences actually evolve along branches"""
        indel_phase = IndelPhase()
        indel_phase.simulate_tree(simulator.tree, simulator.super_sequence, simulator.evolver)

        leaves = collect_leaf_sequences(simulator.tree)

        assert len(leaves) == 2  # Two leaves for basic tree
        # Leaves are Sequence objects after branch evolution
        from simo.sequence import Sequence

        assert all(isinstance(seq, Sequence) for seq in leaves.values())

        # Check that leaf sequences were populated
        for leaf_seq in leaves.values():
            assert len(leaf_seq.data) > 0
            
    def test_alignment_generation(self, simulator):
        """Test alignment dictionary generation"""
        indel_phase = IndelPhase()
        indel_phase.simulate_tree(simulator.tree, simulator.super_sequence, simulator.evolver)
        alignment_dict = indel_phase.generate_alignment_dict(simulator.tree, simulator.super_sequence)
        
        assert len(alignment_dict) == 2  # Two sequences for basic tree
        assert all(isinstance(seq, list) for seq in alignment_dict.values())
        assert all(all(isinstance(char, str) for char in seq)
                   for seq in alignment_dict.values())
        
        # Check that alignment contains gap characters
        all_chars = set()
        for seq in alignment_dict.values():
            all_chars.update(seq)
        assert '-' in all_chars  # Should have gap characters
        
    def test_indel_placeholder_generation(self, simulator):
        """Test placeholder dictionary generation from indel phase"""
        indel_phase = IndelPhase()
        indel_phase.simulate_tree(simulator.tree, simulator.super_sequence, simulator.evolver)
        alignment_dict = indel_phase.generate_alignment_dict(simulator.tree, simulator.super_sequence)
        placeholder_dict = indel_phase.generate_indel_placeholder_dict(alignment_dict)

        assert set(placeholder_dict.keys()) == {'A', 'B'}
        lengths = {len(seq) for seq in placeholder_dict.values()}
        assert len(lengths) == 1
        for seq in placeholder_dict.values():
            assert set(seq).issubset({'X', '-'})


class TestPhaseCollaborators:
    """Tests for extracted phase collaborators."""

    def test_substitution_phase_alignment_matches_placeholders(self, protein_config):
        protein_config.save_root = True
        simulator = Simulator(protein_config)

        indel_phase = IndelPhase()
        indel_phase.simulate_tree(simulator.tree, simulator.super_sequence, simulator.evolver)
        alignment_dict = indel_phase.generate_alignment_dict(simulator.tree, simulator.super_sequence)
        placeholder_dict = indel_phase.generate_indel_placeholder_dict(alignment_dict)

        substitution_phase = SubstitutionPhase(simulator.config, simulator.master_rng)
        substitution_tree = Tree(simulator._deep_copy_node(simulator.base_tree.root))
        substitution_alignment = substitution_phase.run(placeholder_dict, substitution_tree)

        assert set(substitution_alignment.keys()) == set(placeholder_dict.keys())
        placeholder_length = len(next(iter(placeholder_dict.values())))
        assert all(len(seq) == placeholder_length for seq in substitution_alignment.values())
        assert substitution_phase.root_sequence_indices is not None

    def test_three_phase_logging_contract(self, protein_config, caplog):
        caplog.set_level(logging.DEBUG, logger="simo.simulator")
        simulator = Simulator(protein_config)

        simulator.run_simulation()

        messages = [record.getMessage() for record in caplog.records if record.name == "simo.simulator"]

        assert any("phase=1 action=indel_simulation" in msg for msg in messages)
        assert any("phase=2 action=substitution_simulation status=start" in msg for msg in messages)
        assert any("phase=3 action=alignment_merge status=start" in msg for msg in messages)

    def test_three_phase_save_root_excludes_inserted_sites(self):
        """save_root should return the original pre-indel root only (length=root_length)."""
        config = SimulationConfig(
            insertion_rate=0.3,
            deletion_rate=0.0,
            zipf_alpha=1.7,
            truncation=5,
            tree="(A:0.5,B:0.5);",
            random_seed=1234,
            root_length=30,
            sequence_type="protein",
            enable_substitutions=True,
            substitution_rate=1.0,
            substitution_model="jtt",
            substitution_algorithm="matrix",
            save_root=True,
        )

        simulator = Simulator(config)
        _ = simulator.run_simulation()

        assert isinstance(simulator.root_sequence, str)
        assert len(simulator.root_sequence) == config.root_length
        assert len(simulator.super_sequence) > config.root_length  # ensure indels happened

        valid_aas = set("ARNDCQEGHILKMFPSTWYV")
        assert set(simulator.root_sequence).issubset(valid_aas)


class TestUnifiedSaveRoot:
    """Tests for unified mode save_root behavior."""

    def test_unified_save_root_dna_outputs_valid_bases(self) -> None:
        config = SimulationConfig(
            insertion_rate=0.1,
            deletion_rate=0.1,
            zipf_alpha=1.7,
            truncation=10,
            tree="(A:0.1,B:0.1);",
            random_seed=777,
            root_length=50,
            sequence_type="dna",
            substitution_rate=1.0,
            enable_substitutions=True,
            substitution_model="jc",
            substitution_algorithm="matrix",
            save_root=True,
            evolution_mode="unified",
        )

        simulator = Simulator(config)
        _ = simulator.run_simulation()

        assert isinstance(simulator.root_sequence, str)
        assert len(simulator.root_sequence) == config.root_length
        assert set(simulator.root_sequence).issubset({"A", "C", "G", "T"})


class TestMultipleSimulations:
    """Test multiple simulation functionality"""
    
    def test_run_multiple_simulations(self, simulator):
        """Test running multiple simulations"""
        msa_list = simulator.run_simulations(3)
        
        assert len(msa_list) == 3
        assert all(isinstance(msa, MSA) for msa in msa_list)
        assert all(len(msa.alignments) == 2 for msa in msa_list)
        
    def test_single_simulation_wrapper(self, simulator):
        """Test that single simulation wrapper works correctly"""
        msa_list = simulator.run_simulations(1)

        assert len(msa_list) == 1
        assert isinstance(msa_list[0], MSA)
        assert len(msa_list[0].alignments) == 2


class TestReproducibility:
    """Test simulation reproducibility"""
    
    def test_same_seed_reproducibility(self, basic_config):
        """Test that same seed produces identical results"""
        sim1 = Simulator(basic_config)
        sim2 = Simulator(basic_config)
        
        msa1 = sim1.run_simulation()
        msa2 = sim2.run_simulation()
        
        assert msa1.alignments == msa2.alignments
        
    def test_different_seeds_produce_different_results(self, basic_config):
        """Test that different seeds produce different results"""
        config2 = SimulationConfig(
            insertion_rate=0.1,
            deletion_rate=0.1,
            zipf_alpha=1.7,
            truncation=50,
            tree="(A:0.5,B:0.5);",
            random_seed=43,  # Different seed
            root_length=100
        )
        
        sim1 = Simulator(basic_config)
        sim2 = Simulator(config2)
        
        msa1 = sim1.run_simulation()
        msa2 = sim2.run_simulation()
        
        # Should produce different results
        assert msa1.alignments != msa2.alignments


class TestErrorHandling:
    """Test error handling in simulation"""
    
    def test_invalid_tree_file(self, tmp_path):
        """Test handling of invalid tree file"""
        tree_path = tmp_path / "invalid_tree.txt"
        tree_path.write_text("((A:0.1,B:0.2):0.3,C:0.4):0.5")
        
        config = SimulationConfig(
            insertion_rate=0.1,
            deletion_rate=0.1,
            zipf_alpha=1.7,
            truncation=50,
            tree=str(tree_path),
            random_seed=42,
            root_length=100
        )
        
        with pytest.raises(ValueError, match="Failed to initialize tree:"):
            Simulator(config)
            
    def test_nonexistent_tree_file(self):
        """Test handling of nonexistent tree file"""
        config = SimulationConfig(
            insertion_rate=0.1,
            deletion_rate=0.1,
            zipf_alpha=1.7,
            truncation=50,
            tree="/nonexistent/path/tree.txt",
            random_seed=42,
            root_length=100
        )
        
        with pytest.raises(ValueError, match="Failed to initialize tree:"):
            Simulator(config)


class TestPerformanceScenarios:
    """Test various performance scenarios"""
    
    def test_large_root_sequence(self):
        """Test simulation with large root sequence"""
        config = SimulationConfig(
            insertion_rate=0.05,
            deletion_rate=0.05,
            zipf_alpha=1.7,
            truncation=50,
            tree="(A:0.1,B:0.1);",
            random_seed=42,
            root_length=1000  # Large sequence
        )
        
        simulator = Simulator(config)
        msa = simulator.run_simulation()
        
        assert isinstance(msa, MSA)
        assert len(msa.alignments) == 2

    def test_run_simulation_with_integer_sequence(self):
        """Test running a simulation with integer-based sequences"""
        config = SimulationConfig(
            insertion_rate=0.1,
            deletion_rate=0.1,
            zipf_alpha=1.7,
            truncation=50,
            tree="(A:0.5,B:0.5);",
            random_seed=42,
            root_length=100,
            sequence_type='dna'  # This will be used to determine the dtype
        )
        simulator = Simulator(config)
        msa = simulator.run_simulation()

        assert isinstance(msa, MSA)
        assert len(msa.alignments) == 2
        assert 'A' in msa.alignments
        assert 'B' in msa.alignments

        # Check that alignment sequences are valid
        for seq in msa.alignments.values():
            assert isinstance(seq, list)
            # The elements should be integers or the gap character
            assert all(isinstance(char, (np.uint8, str)) for char in seq)
            assert len(seq) > 0
        
    def test_deep_tree(self):
        """Test simulation with deeper tree structure"""
        config = SimulationConfig(
            insertion_rate=0.1,
            deletion_rate=0.1,
            zipf_alpha=1.7,
            truncation=50,
            tree="(((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1):0.1,((E:0.1,F:0.1):0.1,(G:0.1,H:0.1):0.1):0.1);",
            random_seed=42,
            root_length=100
        )
        
        simulator = Simulator(config)
        msa = simulator.run_simulation()
        
        assert isinstance(msa, MSA)
        assert len(msa.alignments) == 8  # 8 leaf nodes
        
    def test_long_branches(self):
        """Test simulation with long branch lengths"""
        config = SimulationConfig(
            insertion_rate=0.1,
            deletion_rate=0.1,
            zipf_alpha=1.7,
            truncation=50,
            tree="(A:2.0,B:2.0);",  # Long branches
            random_seed=42,
            root_length=100
        )
        
        simulator = Simulator(config)
        msa = simulator.run_simulation()
        
        assert isinstance(msa, MSA)
        assert len(msa.alignments) == 2

def test_indel_placeholder_counts():
    cfg = SimulationConfig(
        tree="(A:0.1,B:0.1);",
        root_length=20,
        insertion_rate=0.0,        # ensure a clean sanity-check
        deletion_rate=0.0,         # keep all ancestral sites
        random_seed=42
    )
    sim = Simulator(cfg)
    indel_phase = IndelPhase()
    indel_phase.simulate_tree(sim.tree, sim.super_sequence, sim.evolver)
    alignment_dict = indel_phase.generate_alignment_dict(sim.tree, sim.super_sequence)
    indel_dict = indel_phase.generate_indel_placeholder_dict(alignment_dict)
    for seq in indel_dict.values():
        assert seq.count('X') == cfg.root_length


