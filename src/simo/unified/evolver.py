"""Unified Gillespie evolver combining S/I/D events in single loop.

Uses numpy vectorized operations for efficient rate bookkeeping.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np

from simo.sequence import SuperSequence
from simo.unified.sequence import EvolvingSequence

if TYPE_CHECKING:
    from simo.config import SimulationConfig
    from simo.models.base import SubstitutionModel
    from simo.rate_variation import GammaRateVariation

logger = logging.getLogger(__name__)

# Safety constants (matching evolve.py)
MAX_BRANCH_LENGTH = 1000.0
MIN_SEQUENCE_LENGTH_WARNING = 10


class UnifiedGillespieEvolver:
    """Single Gillespie loop combining Substitution, Insertion, and Deletion events.

    This evolver simulates all three event types competing in continuous time,
    producing more biologically accurate results than the 3-phase approach.

    Key optimizations:
    - O(1) incremental rate updates for substitutions
    - Precomputed exit rates by amino acid state
    - Efficient numpy operations for rate bookkeeping

    Args:
        config: Simulation configuration.
        model: Substitution model (None for indel-only mode).
        rng: Random number generator.
    """

    def __init__(
        self,
        config: SimulationConfig,
        model: Optional[SubstitutionModel],
        rng: np.random.Generator,
    ) -> None:
        if config is None:
            raise ValueError("config parameter is required")
        if rng is None:
            raise ValueError("rng parameter is required")

        self.config = config
        self.model = model
        self.rng = rng

        # Substitution-related state
        self._substitution_enabled = (
            model is not None and config.substitution_rate > 0
        )
        self._exit_rates_by_state: Optional[np.ndarray] = None
        self._Q: Optional[np.ndarray] = None
        self._equilibrium_freqs: Optional[np.ndarray] = None

        if self._substitution_enabled:
            assert model is not None
            Q = model.rate_matrix * config.substitution_rate
            self._Q = Q
            self._exit_rates_by_state = -np.diag(Q)
            self._equilibrium_freqs = model.equilibrium_frequencies

        self._gamma_model: Optional[GammaRateVariation] = None

        logger.debug(
            "UnifiedGillespieEvolver initialized: substitutions=%s, "
            "ins_rate=%.4f, del_rate=%.4f",
            self._substitution_enabled,
            config.insertion_rate,
            config.deletion_rate,
        )

    def init_site_rate_multipliers(
        self,
        seq_len: int,
        gamma_model: GammaRateVariation,
    ) -> np.ndarray:
        """Initialize gamma model and return root site rate multipliers.

        Args:
            seq_len: Initial sequence length.
            gamma_model: GammaRateVariation instance.

        Returns:
            Per-site rate multipliers of length seq_len.
        """
        self._gamma_model = gamma_model
        categories = gamma_model.assign_site_categories(seq_len, self.rng)
        return gamma_model.get_site_rate_multipliers(categories)

    def evolve_branch(
        self,
        sequence: EvolvingSequence,
        branch_length: float,
        super_sequence: SuperSequence,
    ) -> EvolvingSequence:
        """Evolve sequence along branch with combined S/I/D events.

        Creates an internal copy of the input sequence - the parent sequence
        is never modified.

        Args:
            sequence: Parent sequence to evolve from.
            branch_length: Length of phylogenetic branch.
            super_sequence: Global position tracker (modified in place).

        Returns:
            New evolved sequence.

        Raises:
            ValueError: If parameters are invalid.
        """
        self._validate_evolve_inputs(sequence, branch_length, super_sequence)

        # Create working copy (parent sequence unchanged)
        seq = sequence.copy()

        # Handle zero-rate fast path
        if not self._has_any_events():
            return seq

        # Initialize rate bookkeeping
        exit_rates, total_sub_rate = self._init_substitution_rates(seq)
        del_len_for_rate = self._sample_zipf()

        t = 0.0
        while t < branch_length:
            L = len(seq)
            if L == 0:
                logger.warning("Sequence fully deleted during evolution")
                break

            # Compute total rates using SF formulas
            rate_ins = self.config.insertion_rate * (L + 1)
            rate_del = self.config.deletion_rate * (L + del_len_for_rate - 1)
            total_rate = total_sub_rate + rate_ins + rate_del

            if total_rate <= 0:
                break

            # Sample waiting time
            tau = self.rng.exponential(1.0 / total_rate)
            t += tau
            if t >= branch_length:
                break

            # Sample event type
            u = self.rng.random() * total_rate

            if u < total_sub_rate:
                # SUBSTITUTION EVENT
                self._handle_substitution(seq, exit_rates)
                total_sub_rate = float(exit_rates.sum())
            elif u < total_sub_rate + rate_ins:
                # INSERTION EVENT
                exit_rates, total_sub_rate = self._handle_insertion(
                    seq, super_sequence, exit_rates
                )
            else:
                # DELETION EVENT
                actual_del_len = self._sample_zipf()  # Fresh sample for actual deletion
                exit_rates, total_sub_rate = self._handle_deletion(
                    seq, actual_del_len, exit_rates
                )
                del_len_for_rate = self._sample_zipf()  # Resample for next rate calc

        logger.debug(
            "Branch evolution complete: t=%.4f, branch_length=%.4f, final_len=%d",
            t,
            branch_length,
            len(seq),
        )
        return seq

    def _validate_evolve_inputs(
        self,
        sequence: EvolvingSequence,
        branch_length: float,
        super_sequence: SuperSequence,
    ) -> None:
        """Validate inputs to evolve_branch."""
        if sequence is None:
            raise ValueError("sequence parameter is required")
        if super_sequence is None:
            raise ValueError("super_sequence parameter is required")
        if branch_length < 0:
            raise ValueError("Branch length must be non-negative")
        if branch_length > MAX_BRANCH_LENGTH:
            raise ValueError(
                f"Branch length {branch_length} exceeds maximum {MAX_BRANCH_LENGTH}"
            )
        if len(sequence) == 0:
            raise ValueError("Cannot evolve empty sequence")
        if len(sequence) < MIN_SEQUENCE_LENGTH_WARNING:
            logger.warning(
                "Sequence length %d is less than %d, evolution may not be meaningful",
                len(sequence),
                MIN_SEQUENCE_LENGTH_WARNING,
            )

    def _has_any_events(self) -> bool:
        """Check if any event type has non-zero rate."""
        return (
            self._substitution_enabled
            or self.config.insertion_rate > 0
            or self.config.deletion_rate > 0
        )

    def _init_substitution_rates(
        self,
        seq: EvolvingSequence,
    ) -> Tuple[np.ndarray, float]:
        """Initialize per-site exit rates and total substitution rate.

        Returns:
            Tuple of (exit_rates array, total_sub_rate).
        """
        if not self._substitution_enabled:
            return np.array([], dtype=np.float64), 0.0

        # Compute exit rates from amino acid states
        assert self._exit_rates_by_state is not None
        exit_rates = self._exit_rates_by_state[seq.aa_indices].astype(np.float64)

        # Apply site-specific rate multipliers if gamma variation enabled
        if seq.rate_multipliers is not None:
            exit_rates = exit_rates * seq.rate_multipliers

        total_sub_rate = float(exit_rates.sum())
        return exit_rates, total_sub_rate

    def _handle_substitution(
        self,
        seq: EvolvingSequence,
        exit_rates: np.ndarray,
    ) -> None:
        """Handle a substitution event with O(1) rate update.

        Modifies seq and exit_rates in place.
        """
        L = len(seq)
        total_sub = exit_rates.sum()

        # Sample site proportional to exit rates
        site = self.rng.choice(L, p=exit_rates / total_sub)

        old_aa = seq.get_aa(site)

        # Sample new AA from Q row (off-diagonal, normalized)
        assert self._Q is not None
        q_row = self._Q[old_aa].copy()
        q_row[old_aa] = 0.0  # Zero out diagonal

        q_row_sum = q_row.sum()
        if q_row_sum <= 0:
            return  # No valid transitions

        q_row /= q_row_sum  # Normalize
        new_aa = self.rng.choice(len(q_row), p=q_row)

        # Update sequence
        seq.set_aa(site, new_aa)

        # O(1) incremental rate update
        assert self._exit_rates_by_state is not None
        new_exit = self._exit_rates_by_state[new_aa]
        if seq.rate_multipliers is not None:
            new_exit = new_exit * seq.rate_multipliers[site]
        exit_rates[site] = new_exit

    def _handle_insertion(
        self,
        seq: EvolvingSequence,
        super_sequence: SuperSequence,
        exit_rates: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """Handle an insertion event.

        Returns updated (exit_rates, total_sub_rate).
        """
        L = len(seq)

        # Sample insertion position [0, L]
        pos = self.rng.integers(0, L + 1)

        # Sample insertion length from truncated Zipf
        ins_len = self._sample_zipf()

        # Allocate new global position IDs
        start_pos = super_sequence.max_position + 1

        # Check for dtype overflow
        self._check_position_overflow(start_pos + ins_len)

        new_positions = list(range(start_pos, start_pos + ins_len))

        # Sample new AAs from equilibrium frequencies (or zeros for indel-only)
        if self._substitution_enabled and self._equilibrium_freqs is not None:
            new_aa_indices = self.rng.choice(
                len(self._equilibrium_freqs),
                size=ins_len,
                p=self._equilibrium_freqs,
            ).astype(np.int8)
        else:
            new_aa_indices = np.zeros(ins_len, dtype=np.int8)

        # Insert into sequence
        new_rate_multipliers = None
        if seq.rate_multipliers is not None:
            if self._gamma_model is None:
                raise RuntimeError(
                    "Gamma model not initialized for rate variation in unified evolver"
                )
            new_categories = self._gamma_model.assign_site_categories(ins_len, self.rng)
            new_rate_multipliers = self._gamma_model.get_site_rate_multipliers(
                new_categories
            )

        seq.insert(
            int(pos),
            new_positions,
            new_aa_indices,
            new_rate_multipliers=new_rate_multipliers,
        )

        # Insert into super_sequence (for MSA alignment tracking)
        if L > 0:
            # Find reference position in original sequence
            ref_idx = min(int(pos), L - 1)
            ref_pos = seq.positions[ref_idx + ins_len] if pos < L else seq.positions[-1]
            try:
                super_idx = super_sequence.get_index(ref_pos)
            except KeyError:
                # If not found, append at end
                super_idx = len(super_sequence)
        else:
            super_idx = 0
        super_sequence.insert(super_idx, new_positions)

        # Update exit rates for new positions
        if self._substitution_enabled:
            assert self._exit_rates_by_state is not None
            new_exit_rates = self._exit_rates_by_state[new_aa_indices]

            if new_rate_multipliers is not None:
                new_exit_rates = new_exit_rates * new_rate_multipliers

            exit_rates = np.insert(exit_rates, pos, new_exit_rates)

        total_sub_rate = float(exit_rates.sum()) if len(exit_rates) > 0 else 0.0
        return exit_rates, total_sub_rate

    def _handle_deletion(
        self,
        seq: EvolvingSequence,
        del_len: int,
        exit_rates: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """Handle a deletion event.

        Returns updated (exit_rates, total_sub_rate).
        """
        L = len(seq)
        if L == 0:
            return exit_rates, 0.0

        # Sample start position (0-indexed SF range)
        # A deletion of length d covers [s, s+d-1]; to overlap [0, L-1] we need
        # s+d-1 >= 0, i.e. s >= 1-d.  Range [1-d, L) gives L+d-1 values,
        # matching the rate factor deletion_rate * (L + d - 1) in the Gillespie loop.
        low = 1 - del_len
        high = L
        # Guard: unreachable when L >= 1 and d >= 1 (low <= 0 < high),
        # but kept as defensive fallback.
        if low >= high:
            start = 0
        else:
            start = int(self.rng.integers(low, high))

        # Clamp to valid bounds (SF algorithm)
        if start < 0:
            del_len = del_len + start  # Reduce length
            start = 0

        if start + del_len > L:
            del_len = L - start

        if del_len <= 0:
            return exit_rates, float(exit_rates.sum()) if len(exit_rates) > 0 else 0.0

        end = start + del_len - 1

        # Delete from sequence
        seq.delete(start, end)

        # Remove corresponding exit rates
        if self._substitution_enabled and len(exit_rates) > 0:
            exit_rates = np.delete(exit_rates, range(start, end + 1))

        total_sub_rate = float(exit_rates.sum()) if len(exit_rates) > 0 else 0.0
        return exit_rates, total_sub_rate

    def _sample_zipf(self) -> int:
        """Sample from truncated Zipf distribution."""
        x = self.rng.zipf(self.config.zipf_alpha)
        while x > self.config.truncation:
            x = self.rng.zipf(self.config.zipf_alpha)
        return int(x)

    def _check_position_overflow(self, max_pos: int) -> None:
        """Check for position ID overflow."""
        dtype = self.config.dtype
        if dtype == np.uint8 and max_pos > 255:
            raise ValueError(
                f"Position overflow: sequence has grown beyond uint8 capacity "
                f"({max_pos} > 255)"
            )
        elif dtype == np.uint16 and max_pos > 65535:
            raise ValueError(
                f"Position overflow: sequence has grown beyond uint16 capacity "
                f"({max_pos} > 65535)"
            )
