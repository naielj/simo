"""Combined sequence tracking positions and amino acids for unified evolution.

Supports efficient insert/delete operations with numpy-backed AA storage.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class EvolvingSequence:
    """Combined sequence tracking positions and amino acid values.

    Each site has:
    - position: Global position identifier for MSA alignment (stored in list)
    - aa_index: Amino acid index 0-19 (stored in numpy array for vectorized ops)

    The positions list and aa_indices array are always kept in sync.

    Args:
        positions: List of global position IDs for MSA alignment.
        aa_indices: Numpy array of amino acid indices (0-19).
        rate_multipliers: Optional per-site rate multipliers for substitution
            rate variation (gamma). When set, must have the same length as
            positions/aa_indices.
    """

    positions: List[int] = field(default_factory=list)
    aa_indices: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int8))
    rate_multipliers: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        """Validate that positions and aa_indices have the same length."""
        if len(self.positions) != len(self.aa_indices):
            raise ValueError(
                f"positions length {len(self.positions)} != "
                f"aa_indices length {len(self.aa_indices)}"
            )
        if self.rate_multipliers is not None and len(self.rate_multipliers) != len(
            self.positions
        ):
            raise ValueError(
                f"rate_multipliers length {len(self.rate_multipliers)} != "
                f"positions length {len(self.positions)}"
            )

    def __len__(self) -> int:
        """Return the sequence length."""
        return len(self.positions)

    @classmethod
    def create(
        cls,
        positions: List[int],
        aa_indices: List[int],
        rate_multipliers: Optional[np.ndarray] = None,
    ) -> EvolvingSequence:
        """Factory method for creating from lists.

        Args:
            positions: List of global position IDs.
            aa_indices: List of amino acid indices (0-19).
            rate_multipliers: Optional per-site rate multipliers.

        Returns:
            New EvolvingSequence instance.
        """
        if rate_multipliers is not None:
            rate_multipliers = np.array(rate_multipliers, dtype=np.float64, copy=True)
        return cls(
            positions=positions.copy(),
            aa_indices=np.array(aa_indices, dtype=np.int8),
            rate_multipliers=rate_multipliers,
        )

    @classmethod
    def create_numeric(cls, length: int) -> EvolvingSequence:
        """Create a sequence with consecutive position IDs and zero AA indices.

        Useful for initializing root sequences before AA assignment.

        Args:
            length: Sequence length.

        Returns:
            New EvolvingSequence with positions 0..length-1 and zeros for AAs.
        """
        if length < 0:
            raise ValueError(f"length must be non-negative, got {length}")
        return cls(
            positions=list(range(length)),
            aa_indices=np.zeros(length, dtype=np.int8),
            rate_multipliers=None,
        )

    def copy(self) -> EvolvingSequence:
        """Create a deep copy for branch inheritance.

        Returns:
            New EvolvingSequence with copied data.
        """
        return EvolvingSequence(
            positions=self.positions.copy(),
            aa_indices=self.aa_indices.copy(),
            rate_multipliers=None
            if self.rate_multipliers is None
            else self.rate_multipliers.copy(),
        )

    def insert(
        self,
        site: int,
        new_positions: List[int],
        new_aa_indices: np.ndarray,
        new_rate_multipliers: Optional[np.ndarray] = None,
    ) -> None:
        """Insert new positions and AAs at specified site.

        Args:
            site: Index at which to insert (0 to len inclusive).
            new_positions: List of global position IDs to insert.
            new_aa_indices: Array of amino acid indices (0-19) to insert.
            new_rate_multipliers: Optional per-site rate multipliers to insert.

        Raises:
            ValueError: If site is out of bounds or lengths don't match.
        """
        if site < 0 or site > len(self):
            raise ValueError(f"Insert site {site} out of bounds [0, {len(self)}]")
        if len(new_positions) != len(new_aa_indices):
            raise ValueError(
                f"new_positions length {len(new_positions)} != "
                f"new_aa_indices length {len(new_aa_indices)}"
            )
        if new_rate_multipliers is not None and len(new_rate_multipliers) != len(
            new_positions
        ):
            raise ValueError(
                f"new_rate_multipliers length {len(new_rate_multipliers)} != "
                f"new_positions length {len(new_positions)}"
            )
        if self.rate_multipliers is not None and new_rate_multipliers is None:
            raise ValueError(
                "new_rate_multipliers is required when rate_multipliers is set"
            )
        if self.rate_multipliers is None and new_rate_multipliers is not None:
            raise ValueError(
                "new_rate_multipliers provided but sequence has no rate_multipliers"
            )

        # Insert into positions list using slice assignment
        self.positions[site:site] = new_positions

        # Insert into numpy array
        self.aa_indices = np.insert(self.aa_indices, site, new_aa_indices)
        if self.rate_multipliers is not None:
            assert new_rate_multipliers is not None  # validated above
            self.rate_multipliers = np.insert(
                self.rate_multipliers, site, new_rate_multipliers
            )

    def delete(self, start: int, end: int) -> None:
        """Delete from start to end (inclusive).

        Args:
            start: Start index of deletion.
            end: End index of deletion (inclusive).

        Raises:
            ValueError: If range is invalid.
        """
        if start < 0 or end >= len(self) or start > end:
            raise ValueError(
                f"Invalid deletion range [{start}, {end}] for length {len(self)}"
            )

        # Delete from positions list
        del self.positions[start : end + 1]

        # Delete from numpy array
        self.aa_indices = np.delete(self.aa_indices, range(start, end + 1))
        if self.rate_multipliers is not None:
            self.rate_multipliers = np.delete(
                self.rate_multipliers, range(start, end + 1)
            )

    def get_aa(self, site: int) -> int:
        """Get amino acid index at site.

        Args:
            site: Site index.

        Returns:
            Amino acid index (0-19).
        """
        return int(self.aa_indices[site])

    def set_aa(self, site: int, aa_index: int) -> None:
        """Set amino acid index at site.

        Args:
            site: Site index.
            aa_index: Amino acid index (0-19).
        """
        self.aa_indices[site] = aa_index

    def get_position(self, site: int) -> int:
        """Get global position ID at site.

        Args:
            site: Site index.

        Returns:
            Global position ID.
        """
        return self.positions[site]
