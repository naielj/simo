"""Jukes-Cantor (JC69) substitution model for DNA evolution.

Simplest DNA substitution model with equal rates and base frequencies.
"""
import numpy as np
from typing import Optional, Dict
from dataclasses import dataclass
from functools import lru_cache
import warnings

from .registry import register_model


@dataclass(frozen=True)
class JCConfig:
    """Configuration parameters for the Jukes-Cantor model."""

    NUM_NUCLEOTIDES: int = 4
    ZERO_TOLERANCE: float = 1e-8
    MIN_TIME: float = 1e-15
    MAX_TIME: float = 1000.0
    CACHE_SIZE: int = 128


class JCModelError(Exception):
    """Base exception for JC model errors."""
    pass


@register_model("jc")
class JCModel:
    """
    Jukes-Cantor (1969) substitution model for DNA evolution.

    The simplest time-reversible model of nucleotide substitution with:
    - Equal substitution rates between all nucleotides
    - Equal equilibrium frequencies (0.25 for A, C, G, T)
    - Single parameter β (total substitution rate, normalized to 1.0)

    The model has a closed-form solution for P(t):
        P(t)_ij = 0.25 + 0.75 * exp(-4t/3)  if i = j
        P(t)_ij = 0.25 - 0.25 * exp(-4t/3)  if i ≠ j

    Reference: Jukes, T. H., & Cantor, C. R. (1969). Evolution of protein
    molecules. In Mammalian protein metabolism (pp. 21-132).
    """

    alphabet_size: int = 4

    def __init__(self, config: Optional[JCConfig] = None):
        """
        Initialize the Jukes-Cantor model.

        Args:
            config: Configuration parameters (uses defaults if None)
        """
        self.config = config or JCConfig()
        self._is_computed = False

        self._Q: Optional[np.ndarray] = None
        self._pi: np.ndarray = np.array([0.25, 0.25, 0.25, 0.25])

        self.compute_model()

    def compute_model(self) -> None:
        """
        Compute the JC model rate matrix.

        Constructs the rate matrix Q with equal off-diagonal rates.
        The matrix is normalized so the expected rate is 1.0.
        """
        if self._is_computed:
            return

        try:
            beta = 1.0
            off_diag = beta / 3.0

            Q = np.full((4, 4), off_diag)
            np.fill_diagonal(Q, -beta)

            self._Q = Q
            self._is_computed = True

        except Exception as e:
            raise JCModelError(f"Failed to compute JC model: {str(e)}") from e

    @lru_cache(maxsize=128)
    def _transition_probability_cached(self, t_quantized: float) -> np.ndarray:
        """Internal cached method for transition probability calculation."""
        exp_term = np.exp(-4.0 * t_quantized / 3.0)

        diag_val = 0.25 + 0.75 * exp_term
        off_diag_val = 0.25 - 0.25 * exp_term

        P_t = np.full((4, 4), off_diag_val)
        np.fill_diagonal(P_t, diag_val)

        self._validate_transition_matrix(P_t)

        return P_t

    def transition_probability(self, t: float) -> np.ndarray:
        """
        Calculate the transition probability matrix P(t) using closed-form solution.

        Args:
            t: Evolutionary time (must be positive)

        Returns:
            Transition probability matrix P(t)

        Raises:
            JCModelError: If time is invalid
        """
        if not self._is_computed:
            self.compute_model()

        if not isinstance(t, (int, float)) or np.isnan(t) or np.isinf(t):
            raise JCModelError(f"Invalid time value: {t}")

        if t < 0:
            raise JCModelError(f"Time must be non-negative, got {t}")

        if t < self.config.MIN_TIME:
            # For extremely small times, return identity matrix (no evolution)
            # This is mathematically correct: lim(t→0) P(t) = I
            return np.eye(self.config.NUM_NUCLEOTIDES)

        if t > self.config.MAX_TIME:
            warnings.warn(f"Large time value {t} may cause numerical issues")

        t_quantized = round(t, 10)

        return self._transition_probability_cached(t_quantized)

    @property
    def supports_rate_variation(self) -> bool:
        """Return True since JC model supports per-site rate scaling."""
        return True

    def transition_probability_with_rate(self, t: float, rate_multiplier: float) -> np.ndarray:
        """
        Calculate transition probability matrix with rate multiplier.

        Args:
            t: Base evolutionary time
            rate_multiplier: Site-specific rate multiplier (positive)

        Returns:
            Transition probability matrix P(t * rate_multiplier)

        Raises:
            JCModelError: If rate_multiplier is non-positive or t is invalid
        """
        if rate_multiplier <= 0:
            raise JCModelError(f"rate_multiplier must be positive, got {rate_multiplier}")

        scaled_time = t * rate_multiplier
        return self.transition_probability(scaled_time)

    def _validate_transition_matrix(self, P: np.ndarray) -> None:
        """Validate the transition probability matrix."""
        row_sums = P.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=self.config.ZERO_TOLERANCE):
            raise JCModelError(f"Transition matrix rows don't sum to 1.0: {row_sums}")

        if np.any(P < -self.config.ZERO_TOLERANCE) or np.any(P > 1.0 + self.config.ZERO_TOLERANCE):
            raise JCModelError("Transition matrix contains invalid probabilities")

    def validate_model_properties(self) -> Dict[str, bool]:
        """
        Validate mathematical properties of the JC model.

        Returns:
            Dictionary of validation results
        """
        if not self._is_computed:
            self.compute_model()

        results = {}

        assert self._Q is not None
        results['q_row_sums'] = np.allclose(self._Q.sum(axis=1), 0, atol=self.config.ZERO_TOLERANCE)

        left = self._pi[:, None] * self._Q
        right = left.T
        results['detailed_balance'] = np.allclose(left, right, atol=self.config.ZERO_TOLERANCE)

        P_test = self.transition_probability(1.0)
        results['stationarity'] = np.allclose(self._pi @ P_test, self._pi, atol=self.config.ZERO_TOLERANCE)

        P_small = self.transition_probability(1e-6)
        results['identity_limit'] = np.allclose(P_small, np.eye(4), atol=1e-3)

        return results

    @property
    def rate_matrix(self) -> np.ndarray:
        """Get the rate matrix Q."""
        if not self._is_computed:
            self.compute_model()
        assert self._Q is not None
        return self._Q.copy()

    @property
    def equilibrium_frequencies(self) -> np.ndarray:
        """Get the equilibrium nucleotide frequencies (uniform: 0.25 each)."""
        return self._pi.copy()

    @property
    def name(self) -> str:
        """Return the canonical name of this substitution model."""
        return "jc"

    def __repr__(self) -> str:
        """String representation of the JC model."""
        status = "computed" if self._is_computed else "not computed"
        return f"JCModel(status={status}, nucleotides={self.config.NUM_NUCLEOTIDES})"


if __name__ == "__main__":
    model = JCModel()
    print(f"JC Model: {model}")

    print("\n--- Transition Probabilities ---")
    for t in [0.1, 0.5, 1.0, 2.0, 5.0]:
        P_t = model.transition_probability(t)
        print(f"t={t}: P(t) shape={P_t.shape}, diag={P_t[0,0]:.6f}, off_diag={P_t[0,1]:.6f}")

    print("\n--- Model Validation ---")
    validation_results = model.validate_model_properties()
    for test_name, passed in validation_results.items():
        status = "PASS" if passed else "FAIL"
        print(f"{test_name}: {status}")

    print("\n--- Model Properties ---")
    print(f"Equilibrium frequencies: {model.equilibrium_frequencies}")
    print(f"Rate matrix:\n{model.rate_matrix}")
