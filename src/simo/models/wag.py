# File: src/simo/models/wag.py
"""
WAG (Whelan-Goldman) Substitution Model Implementation

Reference:
    Whelan, S., & Goldman, N. (2001). A general empirical model of protein
    evolution derived from multiple protein families using a maximum-likelihood
    approach. Molecular Biology and Evolution, 18(5), 691-699.
    DOI: 10.1093/oxfordjournals.molbev.a003851

Usage:
    from simo.models.registry import load_model
    model = load_model("wag")
    P_t = model.transition_probability(1.0)
"""

import numpy as np
from typing import Optional, Tuple, Dict
from dataclasses import dataclass
from scipy.linalg import expm
import warnings
from functools import lru_cache

from .registry import register_model


@dataclass(frozen=True)
class WAGConfig:
    """Configuration parameters for the WAG model."""

    NUM_AMINO_ACIDS: int = 20
    ZERO_TOLERANCE: float = 1e-8
    BALANCE_TOLERANCE: float = 1e-8
    RECONSTRUCTION_TOLERANCE: float = 1e-10
    MIN_TIME: float = 1e-15
    MAX_TIME: float = 1000.0
    CACHE_SIZE: int = 128


class WAGModelError(Exception):
    """Base exception for WAG model errors."""
    pass


@register_model("wag")
class WAGModel:
    """
    Whelan-Goldman substitution model for amino acid evolution.

    Implements the SubstitutionModel protocol.
    """

    alphabet_size: int = 20

    def __init__(self, config: Optional[WAGConfig] = None):
        """Initialize the WAG model."""
        self.config = config or WAGConfig()
        self._is_computed = False
        self._cache = {}

        self._Q: Optional[np.ndarray] = None
        self._eigenvalues: Optional[np.ndarray] = None
        self._Y: Optional[np.ndarray] = None
        self._Y_inv: Optional[np.ndarray] = None
        self._pi: Optional[np.ndarray] = None
        self._v_matrix: Optional[np.ndarray] = None

        self._initialize_data()

    def _initialize_data(self) -> None:
        """Initialize the empirical data for the WAG model."""
        # Equilibrium frequencies from Whelan & Goldman (2001)
        # Amino acid order: A, R, N, D, C, Q, E, G, H, I, L, K, M, F, P, S, T, W, Y, V
        self._pi_data = np.array([
            0.0866279, 0.043972, 0.0390894, 0.0570451, 0.0193078,
            0.0367281, 0.0580589, 0.0832518, 0.0244313, 0.048466,
            0.086209, 0.0620286, 0.0195027, 0.0384319, 0.0457631,
            0.0695179, 0.0610127, 0.0143859, 0.0352742, 0.0708956
        ])

        # Empirical substitution counts (upper triangle)
        # 190 values representing the symmetric exchangeability matrix
        self._tri_counts = np.array([
            # Row 1 (A): columns 2-20
            0.551571,
            # Row 2 (R): columns 3-20
            0.509848, 0.635346,
            # Row 3 (N): columns 4-20
            0.738998, 0.147304, 5.429420,
            # Row 4 (D): columns 5-20
            1.027040, 0.528191, 0.265256, 0.0302949,
            # Row 5 (C): columns 6-20
            0.908598, 3.035500, 1.543640, 0.616783, 0.0988179,
            # Row 6 (Q): columns 7-20
            1.582850, 0.439157, 0.947198, 6.174160, 0.021352, 5.469470,
            # Row 7 (E): columns 8-20
            1.416720, 0.584665, 1.125560, 0.865584, 0.306674, 0.330052, 0.567717,
            # Row 8 (G): columns 9-20
            0.316954, 2.137150, 3.956290, 0.930676, 0.248972, 4.294110, 0.570025, 0.249410,
            # Row 9 (H): columns 10-20
            0.193335, 0.186979, 0.554236, 0.039437, 0.170135, 0.113917, 0.127395, 0.0304501, 0.138190,
            # Row 10 (I): columns 11-20
            0.397915, 0.497671, 0.131528, 0.0848047, 0.384287, 0.869489, 0.154263, 0.0613037, 0.499462, 3.170970,
            # Row 11 (L): columns 12-20
            0.906265, 5.351420, 3.012010, 0.479855, 0.0740339, 3.894900, 2.584430, 0.373558, 0.890432, 0.323832, 0.257555,
            # Row 12 (K): columns 13-20
            0.893496, 0.683162, 0.198221, 0.103754, 0.390482, 1.545260, 0.315124, 0.174100, 0.404141, 4.257460, 4.854020, 0.934276,
            # Row 13 (M): columns 14-20
            0.210494, 0.102711, 0.0961621, 0.0467304, 0.398020, 0.0999208, 0.0811339, 0.049931, 0.679371, 1.059470, 2.115170, 0.088836, 1.190630,
            # Row 14 (F): columns 15-20
            1.438550, 0.679489, 0.195081, 0.423984, 0.109404, 0.933372, 0.682355, 0.243570, 0.696198, 0.0999288, 0.415844, 0.556896, 0.171329, 0.161444,
            # Row 15 (P): columns 16-20
            3.370790, 1.224190, 3.974230, 1.071760, 1.407660, 1.028870, 0.704939, 1.341820, 0.740169, 0.319440, 0.344739, 0.967130, 0.493905, 0.545931, 1.613280,
            # Row 16 (S): columns 17-20
            2.121110, 0.554413, 2.030060, 0.374866, 0.512984, 0.857928, 0.822765, 0.225833, 0.473307, 1.458160, 0.326622, 1.386980, 1.516120, 0.171903, 0.795384, 4.378020,
            # Row 17 (T): columns 18-20
            0.113133, 1.163920, 0.0719167, 0.129767, 0.717070, 0.215737, 0.156557, 0.336983, 0.262569, 0.212483, 0.665309, 0.137505, 0.515706, 1.529640, 0.139405, 0.523742, 0.110864,
            # Row 18 (W): columns 19-20
            0.240735, 0.381533, 1.086000, 0.325711, 0.543833, 0.227710, 0.196303, 0.103604, 3.873440, 0.420170, 0.398618, 0.133264, 0.428437, 6.454280, 0.216046, 0.786993, 0.291148, 2.485390,
            # Row 19 (Y): columns 20-20
            2.006010, 0.251849, 0.196246, 0.152335, 1.002140, 0.301281, 0.588731, 0.187247, 0.118358, 7.821300, 1.800340, 0.305434, 2.058450, 0.649892, 0.314887, 0.232739, 1.388230, 0.365369, 0.314730,
        ], dtype=float)

        self._validate_data()

    def _validate_data(self) -> None:
        """Validate the empirical data."""
        n = self.config.NUM_AMINO_ACIDS
        expected_tri_count = n * (n - 1) // 2

        if len(self._pi_data) != n:
            raise WAGModelError(f"Expected {n} amino acid frequencies, got {len(self._pi_data)}")

        if len(self._tri_counts) != expected_tri_count:
            raise WAGModelError(f"Expected {expected_tri_count} substitution counts, got {len(self._tri_counts)}")

        if not np.isclose(self._pi_data.sum(), 1.0):
            raise WAGModelError(f"Amino acid frequencies sum to {self._pi_data.sum():.6f}, expected 1.0")

        if np.any(self._pi_data <= 0):
            raise WAGModelError("All amino acid frequencies must be positive")

        if np.any(self._tri_counts < 0):
            raise WAGModelError("All substitution counts must be non-negative")

    def compute_model(self) -> None:
        """
        Compute the WAG model components.

        This method builds the rate matrix Q, performs eigendecomposition,
        and validates the resulting model.
        """
        if self._is_computed:
            return

        try:
            # Build the symmetric substitution matrix S
            S = self._build_substitution_matrix()

            # Construct the rate matrix Q
            Q = self._build_rate_matrix(S)

            # Scale Q to evolutionary time units
            Q_scaled = self._scale_rate_matrix(Q)

            # Perform eigendecomposition
            eigenvalues, Y, Y_inv, v_matrix = self._eigendecomposition(Q_scaled)

            # Validate the decomposition
            self._validate_decomposition(Q_scaled, eigenvalues, Y, Y_inv)

            # Store results
            self._Q = Q_scaled
            self._eigenvalues = eigenvalues
            self._Y = Y
            self._Y_inv = Y_inv
            self._pi = self._pi_data.copy()
            self._v_matrix = v_matrix

            self._is_computed = True

        except Exception as e:
            raise WAGModelError(f"Failed to compute WAG model: {str(e)}") from e

    def _build_substitution_matrix(self) -> np.ndarray:
        """Build the symmetric substitution matrix S from empirical counts."""
        n = self.config.NUM_AMINO_ACIDS
        S = np.zeros((n, n))

        k = 0
        for i in range(n):
            for j in range(i):
                S[i, j] = S[j, i] = self._tri_counts[k]
                k += 1

        return S

    def _build_rate_matrix(self, S: np.ndarray) -> np.ndarray:
        """Build the rate matrix Q from the substitution matrix S."""
        # Q_ij = S_ij * π_j for i ≠ j
        Q = S * self._pi_data[np.newaxis, :]

        # Set diagonal to zero initially
        np.fill_diagonal(Q, 0.0)

        # Set diagonal elements to ensure row sums are zero
        Q -= np.diag(Q.sum(axis=1))

        return Q

    def _scale_rate_matrix(self, Q: np.ndarray) -> np.ndarray:
        """Scale the rate matrix Q to evolutionary time units."""
        # Calculate the average substitution rate
        rate = -(self._pi_data * np.diag(Q)).sum()

        if rate <= 0:
            raise WAGModelError(f"Invalid substitution rate: {rate}")

        # Scale Q so that the average rate is 1.0
        Q_scaled = Q / rate

        return Q_scaled

    def _eigendecomposition(self, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Perform eigendecomposition of the rate matrix Q."""
        # Use symmetrization for numerical stability
        sqrt_pi = np.sqrt(self._pi_data)

        # Avoid division by very small numbers
        min_sqrt_pi = np.min(sqrt_pi)
        if min_sqrt_pi < 1e-10:
            warnings.warn(f"Very small amino acid frequency detected: {min_sqrt_pi**2:.2e}")

        # Build transformation matrices
        T = np.diag(sqrt_pi)
        T_inv = np.diag(1.0 / sqrt_pi)

        # Symmetrize: M = T * Q * T^(-1)
        M = T @ Q @ T_inv

        # Eigendecomposition of symmetric matrix
        eigenvalues, v_matrix = np.linalg.eigh(M)

        # Sort eigenvalues and eigenvectors in descending order
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        v_matrix = v_matrix[:, idx]

        # Transform back to original space
        Y = T_inv @ v_matrix
        Y_inv = v_matrix.T @ T

        return eigenvalues, Y, Y_inv, v_matrix

    def _validate_decomposition(self, Q: np.ndarray, eigenvalues: np.ndarray, Y: np.ndarray, Y_inv: np.ndarray) -> None:
        """Validate the eigendecomposition results."""
        # Check reconstruction
        lambda_matrix = np.diag(eigenvalues)
        Q_reconstructed = Y @ lambda_matrix @ Y_inv

        if not np.allclose(Q, Q_reconstructed, atol=self.config.RECONSTRUCTION_TOLERANCE):
            raise WAGModelError("Eigendecomposition reconstruction failed")

        # Check eigenvalue structure
        zero_evals = np.abs(eigenvalues) < self.config.ZERO_TOLERANCE
        neg_evals = eigenvalues < -self.config.ZERO_TOLERANCE

        if np.sum(zero_evals) != 1:
            raise WAGModelError(f"Expected 1 zero eigenvalue, found {np.sum(zero_evals)}")

        if np.sum(neg_evals) != self.config.NUM_AMINO_ACIDS - 1:
            raise WAGModelError(f"Expected {self.config.NUM_AMINO_ACIDS - 1} negative eigenvalues, found {np.sum(neg_evals)}")


    @lru_cache(maxsize=128)
    def _transition_probability_cached(self, t_quantized: float) -> np.ndarray:
        """Internal cached method for transition probability calculation."""
        assert self._eigenvalues is not None and self._Y is not None and self._Y_inv is not None
        # Calculate P(t) = Y * exp(Λt) * Y^(-1)
        exp_lambda_t = np.diag(np.exp(self._eigenvalues * t_quantized))
        P_t = self._Y @ exp_lambda_t @ self._Y_inv

        # Validate result
        self._validate_transition_matrix(P_t)

        return P_t

    def transition_probability(self, t: float) -> np.ndarray:
        """
        Calculate the transition probability matrix P(t) = exp(Qt).

        Args:
            t: Evolutionary time (must be positive)

        Returns:
            Transition probability matrix P(t)

        Raises:
            WAGModelError: If time is invalid or model not computed
        """
        if not self._is_computed:
            self.compute_model()

        # Validate time parameter
        if not isinstance(t, (int, float)) or np.isnan(t) or np.isinf(t):
            raise WAGModelError(f"Invalid time value: {t}")

        if t < 0:
            raise WAGModelError(f"Time must be non-negative, got {t}")

        if t < self.config.MIN_TIME:
            # For extremely small times, return identity matrix (no evolution)
            # This is mathematically correct: lim(t→0) P(t) = I
            return np.eye(self.config.NUM_AMINO_ACIDS)

        if t > self.config.MAX_TIME:
            warnings.warn(f"Large time value {t} may cause numerical issues")

        # Quantize time to 10 decimal places for cache efficiency
        t_quantized = round(t, 10)

        return self._transition_probability_cached(t_quantized)

    @property
    def supports_rate_variation(self) -> bool:
        """Return True since WAG model supports per-site rate scaling."""
        return True

    def transition_probability_with_rate(self, t: float, rate_multiplier: float) -> np.ndarray:
        """
        Calculate transition probability matrix with rate multiplier.

        This method provides efficient computation of P(t * rate_multiplier)
        for gamma rate variation. It uses the same caching mechanism as the
        standard transition_probability method.

        Args:
            t: Base evolutionary time
            rate_multiplier: Site-specific rate multiplier (positive)

        Returns:
            Transition probability matrix P(t * rate_multiplier)

        Raises:
            WAGModelError: If rate_multiplier is non-positive or t is invalid
        """
        if rate_multiplier <= 0:
            raise WAGModelError(f"rate_multiplier must be positive, got {rate_multiplier}")

        # Simply scale time and use existing transition probability method
        # This leverages all existing validation and caching
        scaled_time = t * rate_multiplier
        return self.transition_probability(scaled_time)

    def _validate_transition_matrix(self, P: np.ndarray) -> None:
        """Validate the transition probability matrix."""
        # Check row sums
        row_sums = P.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=self.config.ZERO_TOLERANCE):
            raise WAGModelError(f"Transition matrix rows don't sum to 1.0: {row_sums}")

        # Check bounds
        if np.any(P < -self.config.ZERO_TOLERANCE) or np.any(P > 1.0 + self.config.ZERO_TOLERANCE):
            raise WAGModelError("Transition matrix contains invalid probabilities")

    def validate_model_properties(self) -> Dict[str, bool]:
        """
        Validate all mathematical properties of the WAG model.

        Returns:
            Dictionary of validation results
        """
        if not self._is_computed:
            self.compute_model()
        assert self._Q is not None and self._pi is not None
        assert self._eigenvalues is not None and self._v_matrix is not None

        results = {}

        # Test 1: Q row sums should be zero
        results['q_row_sums'] = np.allclose(self._Q.sum(axis=1), 0, atol=self.config.ZERO_TOLERANCE)

        # Test 2: Detailed balance
        left = self._pi[:, None] * self._Q
        right = left.T
        results['detailed_balance'] = np.allclose(left, right, atol=self.config.BALANCE_TOLERANCE)

        # Test 3: Eigenvalue structure
        zero_evals = np.abs(self._eigenvalues) < self.config.ZERO_TOLERANCE
        neg_evals = self._eigenvalues < -self.config.ZERO_TOLERANCE
        results['eigenvalue_structure'] = (np.sum(zero_evals) == 1 and np.sum(neg_evals) == 19)

        # Test 4: Eigenvector orthogonality
        results['orthogonality'] = np.allclose(self._v_matrix.T @ self._v_matrix, np.eye(20), atol=self.config.ZERO_TOLERANCE)

        # Test 5: Stationarity
        P_test = self.transition_probability(1.0)
        results['stationarity'] = np.allclose(self._pi @ P_test, self._pi, atol=self.config.ZERO_TOLERANCE)

        # Test 6: Comparison with matrix exponential
        P_direct = expm(self._Q * 1.0)
        results['expm_comparison'] = np.allclose(P_test, P_direct, atol=self.config.ZERO_TOLERANCE)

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
        """Get the normalised equilibrium amino acid frequencies."""
        return (self._pi_data / self._pi_data.sum()).copy()

    @property
    def eigenvalues(self) -> np.ndarray:
        """Get the eigenvalues of the rate matrix."""
        if not self._is_computed:
            self.compute_model()
        assert self._eigenvalues is not None
        return self._eigenvalues.copy()

    @property
    def name(self) -> str:
        """Return the canonical name of this substitution model."""
        return "wag"

    def __repr__(self) -> str:
        """String representation of the WAG model."""
        status = "computed" if self._is_computed else "not computed"
        return f"WAGModel(status={status}, amino_acids={self.config.NUM_AMINO_ACIDS})"