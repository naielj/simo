"""Substitution-phase collaborator extracted from Simulator helpers.

Handles amino acid sampling, CTMC evolution, and placeholder expansion.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np

from simo.alphabet import indices_to_amino_acids_fast, indices_to_nucleotides_fast
from simo.config import SimulationConfig
from simo.models.base import SubstitutionModel
from simo.models.registry import load_model
from simo.substitution import SubstitutionEvolver
from simo.tree import Node, Tree

logger = logging.getLogger(__name__)


class SubstitutionPhase:
    """Collaborator responsible for substitution-only evolution along the tree."""

    def __init__(self, config: SimulationConfig, master_rng: np.random.Generator) -> None:
        if config is None:
            raise ValueError("config parameter is required and cannot be None")
        if master_rng is None:
            raise ValueError("master_rng parameter is required and cannot be None")

        self._config = config
        self._master_rng = master_rng
        self.root_sequence_indices: Optional[List[int]] = None

        self._substitution_model: Optional[SubstitutionModel] = None

    def _get_substitution_model(self) -> SubstitutionModel:
        """Load the substitution model once and reuse it across simulations."""
        if self._substitution_model is None:
            model_name = getattr(self._config, "substitution_model", "jtt")
            self._substitution_model = load_model(model_name)
        return self._substitution_model

    def run(
        self,
        indel_placeholder_dict: Dict[str, str],
        tree: Tree,
    ) -> Dict[str, str]:
        """Run substitution-only simulation for the supplied tree."""
        if not indel_placeholder_dict:
            raise ValueError("No sequences found for substitution simulation")
        if tree.root is None:
            raise ValueError("tree must have a root node")

        alignment_length = self._validate_alignment_lengths(indel_placeholder_dict)
        ancestral_site_count = sum(1 for char in next(iter(indel_placeholder_dict.values())) if char == "X")

        logger.debug(
            "Alignment length: %d, Ancestral sites: %d, Gaps: %d",
            alignment_length,
            ancestral_site_count,
            alignment_length - ancestral_site_count,
        )

        logger.debug("Generating amino acids for full alignment length %d positions", alignment_length)
        substitution_model = self._get_substitution_model()
        root_amino_acids = self.generate_root_amino_acids(alignment_length, substitution_model)
        self.root_sequence_indices = root_amino_acids.copy() if self._config.save_root else None

        sim_rng = np.random.default_rng(seed=self._master_rng.integers(0, 2**32))
        substitution_evolver = SubstitutionEvolver(
            substitution_model, self._config, sim_rng, self._config.substitution_rate
        )

        self._apply_rate_variation(substitution_evolver, alignment_length, sim_rng)

        substitution_sequences = self.evolve_tree(
            tree.root,
            root_amino_acids,
            substitution_evolver,
        )

        return {
            name: self.to_string(sequence_indices)
            for name, sequence_indices in substitution_sequences.items()
        }

    def generate_root_amino_acids(self, length: int, model: SubstitutionModel) -> List[int]:
        """Generate a root amino acid sequence using the model's equilibrium frequencies."""
        if length <= 0:
            raise ValueError("length must be positive for root amino acid generation")

        if hasattr(model, "equilibrium_frequencies"):
            equilibrium_freqs = model.equilibrium_frequencies
        else:
            alphabet_size = model.alphabet_size
            equilibrium_freqs = np.full(alphabet_size, 1.0 / alphabet_size)

        root_sequence = self._master_rng.choice(
            model.alphabet_size, size=length, p=equilibrium_freqs
        )

        return root_sequence.tolist()

    def evolve_tree(
        self,
        node: Node,
        parent_sequence: List[int],
        substitution_evolver: SubstitutionEvolver,
    ) -> Dict[str, List[int]]:
        """Recursively evolve substitution sequences along the tree."""
        if node.distance_to_parent is not None and node.distance_to_parent < 0:
            raise ValueError(
                f"Branch length must be non-negative, got {node.distance_to_parent}"
            )

        if node.distance_to_parent is None or node.distance_to_parent == 0:
            current_sequence = parent_sequence.copy()
        else:
            current_sequence = substitution_evolver.evolve_branch(parent_sequence, node.distance_to_parent)

        if node.is_leaf():
            return {node.name: current_sequence}

        leaf_sequences: Dict[str, List[int]] = {}
        for child in node.children:
            child_sequences = self.evolve_tree(child, current_sequence, substitution_evolver)
            leaf_sequences.update(child_sequences)

        return leaf_sequences

    def to_string(self, sequence_indices: List[int]) -> str:
        """Convert a list of sequence indices to string representation based on sequence type."""
        if self._config.sequence_type == 'protein':
            return indices_to_amino_acids_fast(sequence_indices)
        elif self._config.sequence_type == 'dna':
            return indices_to_nucleotides_fast(sequence_indices)
        else:
            raise ValueError(f"Unsupported sequence type for substitutions: {self._config.sequence_type}")

    def _validate_alignment_lengths(self, indel_placeholder_dict: Dict[str, str]) -> int:
        """Ensure all indel placeholder sequences share the same alignment length."""
        iterator = iter(indel_placeholder_dict.values())
        first_sequence = next(iterator)
        alignment_length = len(first_sequence)

        for name, sequence in indel_placeholder_dict.items():
            if len(sequence) != alignment_length:
                raise ValueError(
                    f"Sequence length mismatch in indel placeholder results: "
                    f"{name} has length {len(sequence)}, expected {alignment_length}"
                )

        return alignment_length

    def _apply_rate_variation(
        self,
        substitution_evolver: SubstitutionEvolver,
        alignment_length: int,
        rng: np.random.Generator,
    ) -> None:
        """Apply gamma rate variation settings to the evolver when enabled."""
        if not self._config.enable_substitution_rate_variation:
            substitution_evolver.set_site_rate_multipliers(None)
            return

        from simo.rate_variation import GammaRateVariation

        logger.debug(
            "Setting up gamma rate variation: alpha=%g, k=%d",
            self._config.gamma_alpha,
            self._config.gamma_categories,
        )

        gamma_model = GammaRateVariation(self._config.gamma_alpha, self._config.gamma_categories)
        site_categories = gamma_model.assign_site_categories(alignment_length, rng)
        site_rate_multipliers = gamma_model.get_site_rate_multipliers(site_categories)

        substitution_evolver.set_site_rate_multipliers(site_rate_multipliers)

        logger.debug(
            "Applied gamma rate variation to %d sites: min_rate=%.4f, max_rate=%.4f",
            alignment_length,
            site_rate_multipliers.min(),
            site_rate_multipliers.max(),
        )
