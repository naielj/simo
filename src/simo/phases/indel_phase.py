"""Indel-phase collaborator extracted from Simulator for clarity.

Handles Gillespie tree traversal and indel alignment generation.
"""
from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np

from simo.evolve import SequenceEvolver
from simo.merger import GAP_CHARACTER
from simo.sequence import Sequence, SuperSequence
from simo.tree import Node, Tree

logger = logging.getLogger(__name__)


class IndelPhase:
    """Collaborator responsible for the indel phase of the SIMO workflow."""

    def simulate_tree(
        self,
        tree: Tree,
        super_sequence: SuperSequence,
        evolver: SequenceEvolver,
    ) -> None:
        """Simulate indel events along the entire tree."""

        def _rec_simulate(node: Node, depth: int = 0) -> None:
            assert isinstance(node.sequence, Sequence)
            for child in node.children:
                super_seq_len_before = len(super_sequence)
                max_pos_before = super_sequence.max_position

                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "%sBefore evolving %s: super_seq_len=%d, max_pos=%d, parent_seq_len=%d, distance=%g",
                        "  " * depth,
                        child.name,
                        super_seq_len_before,
                        max_pos_before,
                        len(node.sequence),
                        child.distance_to_parent,
                    )

                child.sequence = evolver.evolve_branch(
                    node.sequence, child.distance_to_parent, super_sequence
                )

                super_seq_len_after = len(super_sequence)
                max_pos_after = super_sequence.max_position

                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "%sAfter evolving %s: super_seq_len=%d (Δ=%d), max_pos=%d (Δ=%d), child_seq_len=%d",
                        "  " * depth,
                        child.name,
                        super_seq_len_after,
                        super_seq_len_after - super_seq_len_before,
                        max_pos_after,
                        max_pos_after - max_pos_before,
                        len(child.sequence),
                    )

                _rec_simulate(child, depth + 1)

        if tree.root is None:
            raise ValueError("tree must have a root node")

        _rec_simulate(tree.root)

    def generate_alignment_dict(
        self,
        tree: Tree,
        super_sequence: SuperSequence,
    ) -> Dict[str, List[str]]:
        """Generate the indel alignment dictionary over all leaf sequences."""
        leaves_sequences = self._collect_leaves(tree)
        super_sequence_data = np.array(super_sequence.data)

        if not leaves_sequences:
            return {}

        if len(leaves_sequences) <= 4:
            return {
                name: self._align_small_tree(super_sequence_data, sequence)
                for name, sequence in leaves_sequences.items()
            }

        return self._align_large_tree(super_sequence_data, leaves_sequences)

    def generate_indel_placeholder_dict(
        self,
        alignment_dict: Dict[str, List[str]],
    ) -> Dict[str, str]:
        """Convert an alignment dictionary into the X/- placeholder format."""
        placeholder_dict: Dict[str, str] = {}
        for name, alignment in alignment_dict.items():
            placeholder_sequence = []
            for value in alignment:
                if value == GAP_CHARACTER:
                    placeholder_sequence.append(GAP_CHARACTER)
                else:
                    placeholder_sequence.append("X")
            placeholder_dict[name] = "".join(placeholder_sequence)

        return placeholder_dict

    @staticmethod
    def _align_small_tree(
        super_sequence_data: np.ndarray,
        sequence: Sequence,
    ) -> List[str]:
        mask = np.isin(super_sequence_data, sequence.data)
        alignment = np.where(mask, super_sequence_data, -1)
        return [str(x) if x != -1 else GAP_CHARACTER for x in alignment]

    @staticmethod
    def _align_large_tree(
        super_sequence_data: np.ndarray,
        leaves_sequences: Dict[str, Sequence],
    ) -> Dict[str, List[str]]:
        leaf_names = list(leaves_sequences.keys())
        leaf_sequences_data = [np.array(seq.data) for seq in leaves_sequences.values()]
        num_leaves = len(leaf_names)
        super_seq_len = len(super_sequence_data)

        alignment_matrix = np.zeros((num_leaves, super_seq_len), dtype=bool)

        for i, leaf_data in enumerate(leaf_sequences_data):
            alignment_matrix[i] = np.isin(super_sequence_data, leaf_data)

        super_sequence_str = super_sequence_data.astype(str)
        gap_char = GAP_CHARACTER

        alignments_dict: Dict[str, List[str]] = {}
        for i, name in enumerate(leaf_names):
            alignment = np.where(alignment_matrix[i], super_sequence_str, gap_char)
            alignments_dict[name] = alignment.tolist()
        return alignments_dict

    @staticmethod
    def _collect_leaves(tree: Tree) -> Dict[str, Sequence]:
        sequences: Dict[str, Sequence] = {}

        def _rec_collect(node: Node) -> None:
            if not node.children:
                if node.name in sequences:
                    raise ValueError(f"Duplicate leaf name: '{node.name}'")
                assert isinstance(node.sequence, Sequence)
                sequences[node.name] = node.sequence
            for child in node.children:
                _rec_collect(child)

        if tree.root is not None:
            _rec_collect(tree.root)

        return sequences

