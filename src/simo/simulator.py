"""Simulation orchestrator coordinating SIMO evolution phases.

Manages RNG seeding, per-simulation state, and root generation.
"""
import logging
import os
from typing import Dict, List
import numpy as np

from simo.config import SimulationConfig
from simo.sequence import SuperSequence
from simo.evolve import SequenceEvolver
from simo.merger import SequenceMerger
from simo.msa import MSA
from simo.tree import Tree, Node, tree_from_newick_format
from simo.phases import IndelPhase, SubstitutionPhase, UnifiedPhase

logger = logging.getLogger(__name__)

# Constants for validation
MAX_REASONABLE_SIMULATIONS = 1000000  # Maximum reasonable number of simulations


class Simulator:
    """
    Simulator is a class designed to manage and execute genetic sequence evolution simulations
    based on a phylogenetic tree structure.

    The Simulator class uses a base tree, specified simulation configurations, and
    sequence evolutionary models to generate simulated sequence alignments. It supports
    multiple independent simulations, storing results in a common output format.
    Simulation results can be exported or analyzed further.

    Attributes:
        config (SimulationConfig): Configuration settings for the simulation.
        master_rng (np.random.Generator): Master random number generator.
        base_tree (Tree): Initial cached tree structure for simulations.
        tree (Tree): Copy of the current tree structure during simulation.
        super_sequence (SuperSequence): Supersequence used for simulation.
        evolver (SequenceEvolver): Evolution model used to simulate genetic sequences.
    """

    def __init__(self, config: SimulationConfig):
        if config is None:
            raise ValueError("config parameter is required and cannot be None")
        
        # Use duck typing: check for required attributes instead of strict type checking
        # This allows mock objects in tests while ensuring production safety
        required_attrs = ['tree', 'random_seed', 'root_length', 'insertion_rate', 'deletion_rate', 'zipf_alpha', 'truncation']
        for attr in required_attrs:
            if not hasattr(config, attr):
                raise TypeError(f"config must have attribute '{attr}', got {type(config)}")
        
        self.config = config
        self.master_rng = np.random.default_rng(seed=config.random_seed)

        # Initialize and cache the Tree structure
        self.base_tree = self._init_tree(config.tree)

        # Phase collaborators for the three-phase workflow
        self._indel_phase = IndelPhase()
        self._substitution_phase = SubstitutionPhase(self.config, self.master_rng)

        # Unified phase collaborator (only used when evolution_mode == "unified")
        self._unified_phase = None
        if getattr(self.config, "evolution_mode", "three_phase") == "unified":
            self._unified_phase = UnifiedPhase(self.config, self.master_rng)

        # Initialize the current simulation state
        self._init_simulation_state(0)

    def _init_tree(self, input_str: str) -> Tree:
        """Initialize Tree object from string or file"""
        if not input_str:
            raise ValueError("Tree string cannot be empty")
        try:
            if os.path.exists(input_str):
                with open(input_str) as f:
                    input_str = f.read()

            input_str = input_str.strip()
            if input_str and not input_str.endswith(";"):
                input_str += ";"

            return tree_from_newick_format(input_str)
        except (IOError, ValueError) as e:
            raise ValueError(f"Failed to initialize tree: {e}") from e

    def _init_simulation_state(self, sim_index: int) -> None:
        """Initialize or reset the state for a new simulation"""
        sim_rng = self._create_simulation_rng(sim_index)
        self.tree = self._create_simulation_tree()
        self.super_sequence = self._create_root_sequence()
        self.tree.root.sequence = self.super_sequence.copy()
        self.evolver = self._create_evolver(sim_rng)
        if hasattr(self, "_substitution_phase"):
            self._substitution_phase.root_sequence_indices = None
        self.root_sequence_substitutions = None

    def _create_simulation_rng(self, sim_index: int) -> np.random.Generator:
        """Create RNG for a single simulation"""
        sim_seed = self.master_rng.integers(0, 2**32)
        logger.debug("Simulation %d seed: %d", sim_index, sim_seed)
        return np.random.default_rng(seed=sim_seed)

    def _create_simulation_tree(self) -> Tree:
        """Create a deep copy of the base tree for simulation"""
        return Tree(self._deep_copy_node(self.base_tree.root))

    def _create_root_sequence(self) -> SuperSequence:
        """Create the root sequence for the simulation"""
        root_seq = SuperSequence.create_numeric(self.config.root_length, dtype=self.config.dtype)

        if self.config.save_root:
            self.root_sequence = root_seq.copy()
        return root_seq

    def _create_evolver(self, rng: np.random.Generator) -> SequenceEvolver:
        """Create and configure sequence evolver"""
        evolver = SequenceEvolver(self.config, rng)
        evolver.max_position = self.config.root_length - 1
        return evolver

    def _deep_copy_node(self, node: Node) -> Node:
        """Create a deep copy of a node and its children"""
        new_node = Node(node.name)
        new_node.distance_to_parent = node.distance_to_parent
        for child in node.children:
            new_child = self._deep_copy_node(child)
            new_node.add_child(new_child, child.distance_to_parent)

        return new_node

    def run_simulations(self, n_sims: int = 1) -> List[MSA]:
        """Run multiple simulations and return list of MSA objects"""
        # Validate parameters
        if not isinstance(n_sims, int):
            raise TypeError(f"n_sims must be an integer, got {type(n_sims)}")
        if n_sims <= 0:
            raise ValueError("n_sims must be positive")
        if n_sims > MAX_REASONABLE_SIMULATIONS:
            raise ValueError(f"n_sims {n_sims} is unreasonably large (max: {MAX_REASONABLE_SIMULATIONS})")
        
        logger.info("Starting %d simulation(s)...", n_sims)
        try:
            if n_sims == 1:
                return [self.run_simulation()]

            msa_list = []
            for i in range(n_sims):
                self._init_simulation_state(i)
                msa = self.run_simulation()
                logger.debug("Simulation %d completed", i + 1)
                msa_list.append(msa)

            logger.info("simulation_batch status=complete n_sims=%d", n_sims)
            return msa_list

        except Exception as e:
            logger.error("Simulation failed: %r", e)
            raise

    def run_simulation(self) -> MSA:
        """Run a single simulation and return MSA object"""
        try:
            # Route based on evolution_mode
            evolution_mode = getattr(self.config, "evolution_mode", "three_phase")
            if evolution_mode == "unified":
                return self._run_unified_simulation()
            elif self.config.enable_substitutions:
                return self._run_three_phase_simulation()
            else:
                # Original indel-only simulation
                self._indel_phase.simulate_tree(self.tree, self.super_sequence, self.evolver)
                alignment_dict = self._indel_phase.generate_alignment_dict(self.tree, self.super_sequence)
                msa = MSA.from_dict(alignment_dict, self.config.sequence_type)
                msa.remove_gap_columns()
                return msa
        except ValueError as e:
            logger.error("Validation failed in simulation: %r", e)
            raise

    def _run_three_phase_simulation(self) -> MSA:
        """
        Run three-phase simulation: indel-only, substitution-only, then merge.
        
        Returns:
            Combined MSA with both indels and substitutions
        """
        
        # logger.debug("Initial root sequence length: %d", self.config.root_length)
        # logger.debug("Initial super_sequence length: %d", len(self.super_sequence))
        
        # Phase 1: Indel-only simulation
        logger.debug("Phase 1: Running indel-only simulation")
        self._indel_phase.simulate_tree(self.tree, self.super_sequence, self.evolver)
        alignment_dict = self._indel_phase.generate_alignment_dict(self.tree, self.super_sequence)

        # logger.debug("SuperSequence length after indel simulation: %d", len(self.super_sequence))
        # logger.debug("SuperSequence max_position: %d", self.super_sequence.max_position)

        logger.debug("phase=1 action=indel_simulation status=complete super_seq_len=%d", len(self.super_sequence))
        indel_placeholder_dict = self._indel_phase.generate_indel_placeholder_dict(alignment_dict)

        if indel_placeholder_dict:
            first_seq = next(iter(indel_placeholder_dict.values()))
            logger.debug("Indel alignment length: %d", len(first_seq))
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug("Indel alignment sequences: %s", list(indel_placeholder_dict.keys()))

        # Phase 2: Substitution-only simulation
        logger.debug("phase=2 action=substitution_simulation status=start")
        substitution_tree = Tree(self._deep_copy_node(self.base_tree.root))
        substitution_alignment_dict = self._substitution_phase.run(
            indel_placeholder_dict, substitution_tree
        )

        if self._substitution_phase.root_sequence_indices is not None:
            self.root_sequence_substitutions = self._substitution_phase.root_sequence_indices

        if substitution_alignment_dict:
            first_seq = next(iter(substitution_alignment_dict.values()))
            logger.debug("Substitution alignment length: %d", len(first_seq))

        logger.debug("phase=2 action=substitution_simulation status=complete")

        # Phase 3: Merge alignments
        logger.debug("phase=3 action=alignment_merge status=start")
        merger = SequenceMerger()
        combined_alignment_dict = merger.merge_indel_and_substitution_msas(
            indel_placeholder_dict, substitution_alignment_dict
        )

        if combined_alignment_dict:
            first_seq = next(iter(combined_alignment_dict.values()))
            logger.debug("Combined alignment length (before gap removal): %d", len(first_seq))
        
        # Validate and create final MSA
        merger.validate_merged_msa(combined_alignment_dict, self.config.sequence_type)
        msa = MSA.from_dict(combined_alignment_dict, self.config.sequence_type)
        
        # Generate true phylogenetic root sequence (if requested)
        # This is the unaligned ancestral sequence before any evolution occurred
        if self.config.save_root:
            logger.debug("Phase 3.1: Generating true phylogenetic root sequence")
            assert self.root_sequence_substitutions is not None
            true_root_indices = self._extract_true_phylogenetic_root_indices(
                self.root_sequence_substitutions, self.super_sequence
            )
            self.root_sequence = self._generate_true_phylogenetic_root(
                indel_placeholder_dict, true_root_indices
            )
        
        # if logger.isEnabledFor(logging.DEBUG):
        #     logger.debug("Alignment length before gap removal: %d", len(msa.alignments[list(msa.alignments.keys())[0]]))
        
        msa.remove_gap_columns()
        
        # if logger.isEnabledFor(logging.DEBUG):
        #     logger.debug("Final alignment length (after gap removal): %d", len(msa.alignments[list(msa.alignments.keys())[0]]))
        
        logger.debug("phase=3 action=alignment_merge status=complete final_len=%d", len(msa.alignments[list(msa.alignments.keys())[0]]))

        return msa

    def _run_unified_simulation(self) -> MSA:
        """Run unified Gillespie simulation with combined S/I/D events.

        Returns:
            MSA with combined indels and substitutions from a single simulation loop.
        """
        logger.debug("Running unified Gillespie simulation")

        if self._unified_phase is None:
            raise RuntimeError("Unified phase not initialized - check evolution_mode")

        # Create simulation RNG
        sim_rng = np.random.default_rng(seed=self.master_rng.integers(0, 2**32))

        # Create evolver
        evolver = self._unified_phase.create_evolver(sim_rng)

        # Generate root amino acids
        root_aa_indices = self._unified_phase.generate_root_amino_acids(
            self.config.root_length
        )

        # Run tree simulation
        self._unified_phase.simulate_tree(
            self.tree, self.super_sequence, evolver, root_aa_indices
        )

        # Store root sequence if requested
        if self.config.save_root:
            if self.config.sequence_type == "protein":
                from simo.alphabet import indices_to_amino_acids_fast

                self.root_sequence = indices_to_amino_acids_fast(
                    root_aa_indices.tolist()
                )
            elif self.config.sequence_type == "dna":
                from simo.alphabet import indices_to_nucleotides_fast

                self.root_sequence = indices_to_nucleotides_fast(
                    root_aa_indices.tolist()
                )
            else:
                # String mode: keep the numeric root saved by _create_root_sequence().
                pass

        # Generate MSA
        msa_dict = self._unified_phase.generate_msa_dict(self.tree, self.super_sequence)

        # Create MSA object
        msa = MSA.from_dict(msa_dict, self.config.sequence_type)
        msa.remove_gap_columns()

        logger.debug(
            "Unified simulation complete: final_len=%d",
            len(next(iter(msa.alignments.values()))) if msa.alignments else 0,
        )

        return msa

    def _generate_true_phylogenetic_root(
        self,
        indel_placeholder_dict: Dict[str, str],
        substitution_root_amino_acids: List[int],
    ) -> str:
        """
        Generate the true phylogenetic root sequence - the unaligned ancestral sequence.

        The true phylogenetic root represents the original ancestral sequence before any
        evolution occurred. It contains only the original sequence characters with no gaps,
        because insertions and deletions hadn't happened yet.

        This is simply the original sequence that was at the root before evolution.

        Args:
            indel_placeholder_dict: Not used, but kept for API compatibility #TODO: remove obsolete arg.
            substitution_root_amino_acids: Root sequence indices for original positions

        Returns:
            True phylogenetic root sequence (unaligned, no gaps)
        """
        from simo.alphabet import indices_to_amino_acids_fast, indices_to_nucleotides_fast

        # Convert indices to characters based on sequence type
        if self.config.sequence_type == 'protein':
            root_chars = indices_to_amino_acids_fast(substitution_root_amino_acids)
        elif self.config.sequence_type == 'dna':
            root_chars = indices_to_nucleotides_fast(substitution_root_amino_acids)
        else:
            raise ValueError(f"Unsupported sequence type for save_root: {self.config.sequence_type}")

        logger.debug("Generated true phylogenetic root: length=%d unaligned ancestral sequence", len(root_chars))

        return root_chars

    def _extract_true_phylogenetic_root_indices(
        self,
        substitution_root_indices: List[int],
        super_sequence: SuperSequence,
    ) -> List[int]:
        """Extract original (pre-indel) root-site indices from an alignment-length root.

        In the three-phase workflow, the substitution phase generates a root state
        over the *full alignment length* (i.e., over `len(super_sequence)` sites),
        which includes positions created by insertions during the indel phase.

        The "true phylogenetic root" we output with `--save-root` should contain
        only the original root sites (positions 0..root_length-1) in their original
        order and exclude any insertion-created positions.
        """
        if substitution_root_indices is None:
            raise ValueError("substitution_root_indices is required for save_root")
        if super_sequence is None:
            raise ValueError("super_sequence is required for root extraction")

        if len(substitution_root_indices) != len(super_sequence):
            raise ValueError(
                "substitution root length mismatch: "
                f"got {len(substitution_root_indices)}, expected {len(super_sequence)}"
            )

        root_len = self.config.root_length
        if root_len <= 0:
            raise ValueError("root_length must be positive for root extraction")

        try:
            return [
                substitution_root_indices[super_sequence.get_index(pos)]
                for pos in range(root_len)
            ]
        except KeyError as e:
            # SuperSequence is append-only and should always contain positions 0..root_len-1.
            raise ValueError(
                f"Original root position {e.args[0]} not found in super_sequence"
            ) from None
    
