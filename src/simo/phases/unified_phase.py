"""Phase collaborator for unified Gillespie evolution.

Handles tree traversal and MSA generation with combined S/I/D events.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Optional, Union

import numpy as np

from simo.alphabet import indices_to_amino_acids_fast, indices_to_nucleotides_fast
from simo.merger import GAP_CHARACTER
from simo.models.registry import load_model
from simo.rate_variation import GammaRateVariation
from simo.sequence import SuperSequence
from simo.tree import Node, Tree
from simo.unified.evolver import UnifiedGillespieEvolver
from simo.unified.sequence import EvolvingSequence

if TYPE_CHECKING:
    from simo.config import SimulationConfig
    from simo.models.base import SubstitutionModel

logger = logging.getLogger(__name__)


class UnifiedPhase:
    """Phase collaborator for unified Gillespie evolution.

    Combines indel and substitution simulation in a single tree traversal,
    producing the final MSA directly without a merge phase.
    """

    def __init__(
        self,
        config: SimulationConfig,
        master_rng: np.random.Generator,
    ) -> None:
        """Initialize the unified phase.

        Args:
            config: Simulation configuration.
            master_rng: Master random number generator for reproducibility.
        """
        if config is None:
            raise ValueError("config parameter is required")
        if master_rng is None:
            raise ValueError("master_rng parameter is required")

        self._config = config
        self._master_rng = master_rng
        self.root_sequence_indices: Optional[List[int]] = None

        # Load substitution model if enabled
        self._model: Optional[SubstitutionModel] = None
        if config.enable_substitutions:
            model_name = getattr(config, "substitution_model", "jtt")
            self._model = load_model(model_name)

    def create_evolver(self, rng: np.random.Generator) -> UnifiedGillespieEvolver:
        """Create a UnifiedGillespieEvolver instance.

        Args:
            rng: Random number generator for this simulation.

        Returns:
            Configured evolver instance.
        """
        return UnifiedGillespieEvolver(self._config, self._model, rng)

    def generate_root_amino_acids(self, length: int) -> np.ndarray:
        """Generate root sequence indices using model equilibrium frequencies.

        Args:
            length: Sequence length.

        Returns:
            Array of state indices for the configured sequence type.
        """
        if length <= 0:
            raise ValueError("length must be positive")

        if self._model is not None:
            if hasattr(self._model, "equilibrium_frequencies"):
                freqs = self._model.equilibrium_frequencies
            else:
                freqs = np.full(self._model.alphabet_size, 1.0 / self._model.alphabet_size)
        else:
            # No model (indel-only): pick a safe alphabet size for the output path.
            if self._config.sequence_type == "dna":
                alphabet_size = 4
            elif self._config.sequence_type == "protein":
                alphabet_size = 20
            else:
                # String mode ignores indices entirely; keep deterministic zeros.
                alphabet_size = 1
            freqs = np.full(alphabet_size, 1.0 / alphabet_size)

        return self._master_rng.choice(len(freqs), size=length, p=freqs)

    def simulate_tree(
        self,
        tree: Tree,
        super_sequence: SuperSequence,
        evolver: UnifiedGillespieEvolver,
        root_aa_indices: np.ndarray,
    ) -> None:
        """Simulate unified evolution along entire tree (depth-first).

        Args:
            tree: Phylogenetic tree to evolve along.
            super_sequence: Global position tracker.
            evolver: UnifiedGillespieEvolver instance.
            root_aa_indices: Amino acid indices for root sequence.
        """
        if tree.root is None:
            raise ValueError("tree must have a root node")

        # Initialize root sequence
        root_positions = list(range(len(root_aa_indices)))
        # Set up gamma rate variation if enabled
        rate_multipliers = None
        if (
            self._config.enable_substitution_rate_variation
            and self._model is not None
        ):
            gamma_model = GammaRateVariation(
                self._config.gamma_alpha, self._config.gamma_categories
            )
            rate_multipliers = evolver.init_site_rate_multipliers(
                len(root_aa_indices), gamma_model
            )

        tree.root.sequence = EvolvingSequence.create(
            root_positions,
            root_aa_indices.tolist(),
            rate_multipliers=rate_multipliers,
        )

        # Store root sequence if requested
        if self._config.save_root:
            self.root_sequence_indices = root_aa_indices.tolist()

        # Recursive tree traversal
        def _rec_simulate(node: Node, depth: int = 0) -> None:
            assert isinstance(node.sequence, EvolvingSequence)
            for child in node.children:
                super_seq_len_before = len(super_sequence)
                max_pos_before = super_sequence.max_position

                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "%sBefore evolving %s: super_seq_len=%d, max_pos=%d, "
                        "parent_seq_len=%d, distance=%g",
                        "  " * depth,
                        child.name,
                        super_seq_len_before,
                        max_pos_before,
                        len(node.sequence),
                        child.distance_to_parent,
                    )

                child.sequence = evolver.evolve_branch(
                    node.sequence,
                    child.distance_to_parent,
                    super_sequence,
                )

                super_seq_len_after = len(super_sequence)
                max_pos_after = super_sequence.max_position

                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "%sAfter evolving %s: super_seq_len=%d (d=%d), "
                        "max_pos=%d (d=%d), child_seq_len=%d",
                        "  " * depth,
                        child.name,
                        super_seq_len_after,
                        super_seq_len_after - super_seq_len_before,
                        max_pos_after,
                        max_pos_after - max_pos_before,
                        len(child.sequence),
                    )

                _rec_simulate(child, depth + 1)

        _rec_simulate(tree.root)

    def generate_msa_dict(
        self,
        tree: Tree,
        super_sequence: SuperSequence,
    ) -> Union[Dict[str, str], Dict[str, List[str]]]:
        """Generate final MSA dictionary from evolved leaf sequences.

        Args:
            tree: Tree with evolved sequences at leaves.
            super_sequence: Global position tracker.

        Returns:
            Dictionary mapping leaf names to aligned sequences.
            For protein/dna: Dict[str, str] (character string)
            For string mode: Dict[str, List[str]] (list of position IDs)
        """
        leaves = self._collect_leaves(tree)

        if not leaves:
            return {}

        super_positions = super_sequence.data

        # String mode returns List[str] to match IndelPhase behavior
        is_string_mode = self._config.sequence_type == "string"

        if is_string_mode:
            msa_dict_list: Dict[str, List[str]] = {}

            for name, seq in leaves.items():
                leaf_position_set = set(seq.positions)
                aligned_elements: List[str] = []
                for pos in super_positions:
                    if pos in leaf_position_set:
                        aligned_elements.append(str(pos))
                    else:
                        aligned_elements.append(GAP_CHARACTER)
                msa_dict_list[name] = aligned_elements

            return msa_dict_list

        # Protein/DNA mode returns joined string
        msa_dict: Dict[str, str] = {}

        for name, seq in leaves.items():
            # Build position set for this leaf
            leaf_position_set = set(seq.positions)

            # Build position-to-aa map for this leaf
            position_to_aa = {
                seq.positions[i]: seq.get_aa(i) for i in range(len(seq))
            }

            # Build aligned sequence
            aligned_chars: List[str] = []
            for pos in super_positions:
                if pos in leaf_position_set:
                    aa_index = position_to_aa[pos]
                    char = self._index_to_char(aa_index)
                    aligned_chars.append(char)
                else:
                    aligned_chars.append(GAP_CHARACTER)

            msa_dict[name] = "".join(aligned_chars)

        return msa_dict

    def _index_to_char(self, aa_index: int) -> str:
        """Convert amino acid index to character based on sequence type."""
        if self._config.sequence_type == "protein":
            return indices_to_amino_acids_fast([aa_index])
        elif self._config.sequence_type == "dna":
            return indices_to_nucleotides_fast([aa_index])
        else:
            # String mode: return position ID as string
            return str(aa_index)

    def _collect_leaves(self, tree: Tree) -> Dict[str, EvolvingSequence]:
        """Collect all leaf sequences from tree."""
        sequences: Dict[str, EvolvingSequence] = {}

        def _rec_collect(node: Node) -> None:
            if not node.children:
                if node.name in sequences:
                    raise ValueError(f"Duplicate leaf name: '{node.name}'")
                assert isinstance(node.sequence, EvolvingSequence)
                sequences[node.name] = node.sequence
            for child in node.children:
                _rec_collect(child)

        if tree.root is not None:
            _rec_collect(tree.root)

        return sequences
