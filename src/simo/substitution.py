"""Substitution-only evolution using pluggable substitution models.

Supports Gillespie and matrix-based algorithms with dependency injection.
"""
import numpy as np
from typing import List, Optional
from simo.config import SimulationConfig, MIN_SUBSTITUTION_RATE
from simo.models.base import SubstitutionModel
from simo.alphabet import indices_to_amino_acids_fast, amino_acid_to_index
import logging

logger = logging.getLogger(__name__)

# Constants for validation
MAX_BRANCH_LENGTH = 1000.0

class SubstitutionEvolver:
    """
    Evolver for amino acid substitutions using pluggable substitution models.
    
    This class simulates substitution-only evolution along phylogenetic branches,
    maintaining constant sequence length while applying amino acid changes based
    on the provided substitution model using either Gillespie or matrix algorithms.
    """
    
    def __init__(
        self, 
        model: SubstitutionModel,
        config: SimulationConfig, 
        rng: np.random.Generator, 
        substitution_rate: float = 1.0
    ):
        if model is None:
            raise ValueError("model parameter is required and cannot be None")
        if config is None:
            raise ValueError("config parameter is required and cannot be None")
        if rng is None:
            raise ValueError("rng parameter is required and cannot be None")
        if not isinstance(rng, np.random.Generator):
            raise TypeError(f"rng must be a numpy.random.Generator instance, got {type(rng)}")
        if substitution_rate < MIN_SUBSTITUTION_RATE:
            raise ValueError(f"substitution_rate must be >= {MIN_SUBSTITUTION_RATE}")
            
        self.model = model
        self.config = config
        self.rng = rng
        self.substitution_rate = substitution_rate

        self.algorithm = config.substitution_algorithm
        self._algorithm_map = {
            "matrix": self.evolve_branch_substitutions_matrix,
            "gillespie": self.evolve_branch_substitutions_gillespie
        }

        if self.algorithm not in self._algorithm_map:
            raise ValueError(f"Unknown substitution algorithm: {self.algorithm}")

        self._evolve_method = self._algorithm_map[self.algorithm]

        # Pre-allocated buffer for cumsum operations (Optimization 2)
        self._cumsum_buffer = None

        # Rate variation support
        self.site_rate_multipliers: Optional[np.ndarray] = None
        self._rate_specific_matrices: dict = {}  # Cache for rate-specific transition matrices

        # Precomputed per-state exit rates for Gillespie (vectorization optimization)
        self._exit_rates_by_state: Optional[np.ndarray] = None
        if self.algorithm == "gillespie" and hasattr(self.model, 'rate_matrix'):
            # Precompute exit rates for all possible amino acid states
            # This converts repeated O(L) Python loops into O(alphabet_size) vectorized operations
            Q = self.model.rate_matrix * self.substitution_rate
            self._exit_rates_by_state = -np.diag(Q)

        logger.debug("Initializing substitution evolver with %s algorithm and %s model", self.algorithm, model.name)
        logger.debug("SubstitutionEvolver initialized with rate %g", substitution_rate)

    def set_site_rate_multipliers(self, rate_multipliers: Optional[np.ndarray]) -> None:
        """
        Set per-site rate multipliers for gamma rate variation.
        
        Args:
            rate_multipliers: Array of rate multipliers for each site (length = sequence length)
        """
        if rate_multipliers is None:
            self.site_rate_multipliers = None
            self._rate_specific_matrices.clear()
            return
            
        if not isinstance(rate_multipliers, np.ndarray):
            rate_multipliers = np.asarray(rate_multipliers)
            
        if len(rate_multipliers) == 0:
            raise ValueError("rate_multipliers cannot be empty")
        if np.any(rate_multipliers <= 0):
            raise ValueError("All rate multipliers must be positive")
            
        self.site_rate_multipliers = rate_multipliers
        self._rate_specific_matrices.clear()  # Clear cache when rates change
        
        logger.debug("Set site rate multipliers: min=%.4f, max=%.4f, mean=%.4f",
                    rate_multipliers.min(), rate_multipliers.max(), rate_multipliers.mean())

    def evolve_branch(
        self, sequence: List[int], branch_length: float
    ) -> List[int]:
        """Evolve sequence using configured algorithm"""
        return self._evolve_method(sequence, branch_length)
    
    def evolve_branch_substitutions_gillespie(
        self,
        sequence: List[int],
        branch_length: float
    ) -> List[int]:
        """
        Evolve a sequence along a branch using substitution-only evolution.
        
        Args:
            sequence: List of amino acid indices (0-19)
            branch_length: Length of the phylogenetic branch
            
        Returns:
            Evolved sequence with substitutions applied
        """
        if branch_length < 0:
            raise ValueError("branch_length must be non-negative")
        if branch_length > MAX_BRANCH_LENGTH:
            raise ValueError(f"branch_length {branch_length} exceeds maximum {MAX_BRANCH_LENGTH}")
        if sequence is None or len(sequence) == 0:
            raise ValueError("sequence cannot be empty")

        # local copies for speed
        rng = self.rng
        
        # Get rate matrix from the model (access via protocol)
        # Note: We assume the model has a rate_matrix property for Gillespie algorithm
        # This is a reasonable assumption for evolutionary models
        if not hasattr(self.model, 'rate_matrix'):
            raise ValueError(f"Model {self.model.name} does not support Gillespie algorithm (no rate_matrix property)")

        Q = self.model.rate_matrix * self.substitution_rate

        seq = sequence.copy()
        L = len(seq)

        # Lazy initialization of precomputed exit rates (for cases where algorithm is set to
        # matrix but gillespie method is called directly, e.g., in tests)
        if self._exit_rates_by_state is None:
            self._exit_rates_by_state = -np.diag(Q)

        # Vectorized exit rate construction using precomputed per-state rates
        # This replaces the O(L) Python list comprehension with O(L) NumPy gather
        seq_array = np.asarray(seq, dtype=np.int32)
        exit_r = self._exit_rates_by_state[seq_array]

        # Apply per-site rate multipliers if available
        if self.site_rate_multipliers is not None:
            if len(self.site_rate_multipliers) != L:
                raise ValueError(f"Rate multipliers length {len(self.site_rate_multipliers)} != sequence length {L}")
            exit_r = exit_r * self.site_rate_multipliers

        total_r = exit_r.sum()

        # Early exit fast path: if first waiting time exceeds branch length, no events occur
        if total_r > 0.0:
            first_wait = rng.exponential(1.0 / total_r)
            if first_wait >= branch_length:
                return seq  # No events, return original sequence
            t = first_wait
        else:
            # No possible events (all exit rates zero)
            return seq

        # Event loop: continue sampling events until branch length exceeded
        while True:
            # 1. Choose site for this event
            site = rng.choice(L, p=exit_r / total_r)

            # u = rng.random() * total_r
            # cumsum = 0.0
            # for site, rate in enumerate(exit_r):
            #     cumsum += rate
            #     if cumsum >= u:
            #         break

            old_aa = seq[site]
            if exit_r[site] == 0.0:  # should never happen if Q is valid
                continue

            # 2. Choose new aa from chain (scaled by site-specific rate)
            if self.site_rate_multipliers is not None:
                site_rate = self.site_rate_multipliers[site]
                probs = Q[old_aa].copy() * site_rate
                probs[old_aa] = 0.0  # remove diagonal
                probs /= exit_r[site]  # normalise
            else:
                probs = Q[old_aa].copy()
                probs[old_aa] = 0.0  # remove diagonal
                probs /= exit_r[site]  # normalise
            new_aa = rng.choice(self.model.alphabet_size, p=probs)

            # 3. Update seq and rates
            seq[site] = new_aa

            # Update exit rate for the new amino acid (with rate variation if applicable)
            if self.site_rate_multipliers is not None:
                new_exit = -Q[new_aa, new_aa] * self.site_rate_multipliers[site]
            else:
                new_exit = -Q[new_aa, new_aa]

            total_r += new_exit - exit_r[site]
            exit_r[site] = new_exit

            # 4. Sample next waiting time
            if total_r <= 0.0:
                break
            t += rng.exponential(1.0 / total_r)
            if t >= branch_length:
                break

        return seq

    def _sample_substitution_time(self, rate: float) -> float:
        """Sample time to next substitution event using exponential distribution."""
        return self.rng.exponential(1.0 / rate)
    
    def evolve_branch_substitutions_matrix(
        self,
        sequence: List[int],
        branch_length: float
    ) -> List[int]:
        """
        Evolve a protein sequence along a single tree branch using matrix exponentiation.

        Each site is treated as an independent continuous-time Markov chain.
        For a branch of length *t*, the transition probability matrix
        :math:`P(t)=e^{Qt}` is obtained from the substitution model.
        For every residue `a` in the input sequence we draw the descendant 
        residue `b` from the categorical distribution given by the row `P(t)[a, :]`.

        Parameters
        ----------
        sequence : list[int]
            Parent-node amino-acid indices (0 to alphabet_size-1).
        branch_length : float
            Evolutionary time of the branch in expected substitutions per site.
            Must satisfy `0 ≤ branch_length ≤ MAX_BRANCH_LENGTH`.

        Returns
        -------
        list[int]
            A *new* list representing the sequence after substitutions.

        Raises
        ------
        ValueError
            If *branch_length* is negative, exceeds `MAX_BRANCH_LENGTH`,
            or *sequence* is empty.

        Notes
        -----
        * Only substitutions are modeled here; insertions and deletions are
        handled elsewhere in the simulator.
        * `rng.choice(alphabet_size, p=...)` implements the categorical draw efficiently.
        * Transition matrices may not be symmetric; detailed balance depends on the model.
        * Branch length is in units of expected substitutions per site
        * The substitution_rate parameter scales the evolutionary time:
            effective_time = branch_length * substitution_rate
        """
        if branch_length < 0:
            raise ValueError("branch_length must be non-negative")
        if branch_length > MAX_BRANCH_LENGTH:
            raise ValueError(
                f"branch_length {branch_length} exceeds maximum {MAX_BRANCH_LENGTH}"
            )
        if sequence is None or len(sequence) == 0:
            raise ValueError("sequence cannot be empty")

        effective_time = branch_length * self.substitution_rate
        
        # Handle per-site rate variation
        if self.site_rate_multipliers is not None:
            if len(self.site_rate_multipliers) != len(sequence):
                raise ValueError(f"Rate multipliers length {len(self.site_rate_multipliers)} != sequence length {len(sequence)}")
            
            # Use site-specific transition probabilities
            probs = self._get_site_specific_probabilities(sequence, effective_time)
        else:
            # Uniform rates: use single transition matrix for all sites
            P_t = self.model.transition_probability(effective_time)
            probs = P_t[np.asarray(sequence, dtype=np.uint8)]

        # Use pre-allocated buffer for cumsum to reduce memory allocations (Optimization 2)
        seq_len = len(sequence)
        alphabet_size = self.model.alphabet_size
        if self._cumsum_buffer is None or self._cumsum_buffer.shape != (seq_len, alphabet_size):
            self._cumsum_buffer = np.empty((seq_len, alphabet_size), dtype=np.float64)
        
        # Reuse buffer instead of allocating new array
        np.cumsum(probs, axis=1, out=self._cumsum_buffer)
        u = self.rng.random(len(sequence))

        # Vectorized equivalent of per-row searchsorted(..., side="left").
        # Counting cumulative probabilities strictly less than u preserves the
        # left-bin edge behavior and maps u >= row sum to alphabet_size before
        # clipping below.
        evolved_sequence = np.count_nonzero(
            self._cumsum_buffer < u[:, None],
            axis=1,
        ).astype(np.uint8, copy=False)
        # Clip to valid range in case of floating point edge cases
        np.clip(evolved_sequence, 0, alphabet_size - 1, out=evolved_sequence)

        return evolved_sequence.tolist()

    def _get_site_specific_probabilities(self, sequence: List[int], base_time: float) -> np.ndarray:
        """
        Get transition probabilities for each site with site-specific rate multipliers.
        
        Args:
            sequence: List of amino acid indices
            base_time: Base evolutionary time (before rate scaling)
            
        Returns:
            Array of probabilities of shape (sequence_length, alphabet_size)
        """
        seq_len = len(sequence)
        alphabet_size = self.model.alphabet_size
        probs = np.empty((seq_len, alphabet_size), dtype=np.float64)
        
        # Group sites by rate category for efficient matrix computation
        assert self.site_rate_multipliers is not None
        unique_rates = np.unique(self.site_rate_multipliers)
        
        for rate in unique_rates:
            # Find all sites with this rate
            site_mask = self.site_rate_multipliers == rate
            site_indices = np.where(site_mask)[0]
            
            if len(site_indices) == 0:
                continue
                
            # Get or compute transition matrix for this rate
            scaled_time = base_time * rate
            cache_key = (scaled_time,)
            
            if cache_key not in self._rate_specific_matrices:
                if self.model.supports_rate_variation:
                    P_t = self.model.transition_probability_with_rate(base_time, rate)
                else:
                    P_t = self.model.transition_probability(scaled_time)
                self._rate_specific_matrices[cache_key] = P_t
            else:
                P_t = self._rate_specific_matrices[cache_key]
            
            # Extract probabilities for sites with this rate
            site_amino_acids = [sequence[i] for i in site_indices]
            site_probs = P_t[np.asarray(site_amino_acids, dtype=np.uint8)]
            
            # Store in the result array
            probs[site_indices] = site_probs
        
        return probs


    def _apply_substitution(self, amino_acid_index: int, remaining_time: float) -> int:
        """
        Apply model-based substitution to an amino acid.
        
        Args:
            amino_acid_index: Current amino acid index (0 to alphabet_size-1)
            remaining_time: Remaining branch time for substitution probability
            
        Returns:
            New amino acid index after substitution
        """
        alphabet_size = self.model.alphabet_size
        if amino_acid_index < 0 or amino_acid_index >= alphabet_size:
            raise ValueError(f"Invalid amino acid index: {amino_acid_index}")
        if remaining_time < 0:
            raise ValueError("remaining_time must be non-negative")
        
        # Get transition probability matrix for remaining time
        P_t = self.model.transition_probability(remaining_time)
        
        # Sample new amino acid based on transition probabilities
        probabilities = P_t[amino_acid_index]
        new_amino_acid = self.rng.choice(alphabet_size, p=probabilities)
        
        return new_amino_acid
    
    def evolve_sequence_array(self, sequence_chars: List[str], branch_length: float) -> List[str]:
        """
        Convenience method for evolving character sequences.
        
        Args:
            sequence_chars: List of amino acid characters
            branch_length: Length of the phylogenetic branch
            
        Returns:
            Evolved sequence as list of amino acid characters
        """
        # Convert to indices
        indices = [amino_acid_to_index(aa) for aa in sequence_chars]
        
        # Evolve using the configured algorithm
        evolved_indices = self.evolve_branch(indices, branch_length)
        
        # Convert back to characters using fast vectorized conversion
        return list(indices_to_amino_acids_fast(evolved_indices))
