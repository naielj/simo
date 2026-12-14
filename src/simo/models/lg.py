# File: src/simo/models/lg.py
"""
LG (Le-Gascuel) Substitution Model Implementation

Reference:
    Le, S. Q., & Gascuel, O. (2008). An improved general amino acid
    replacement matrix. Molecular Biology and Evolution, 25(7), 1307-1320.
    DOI: 10.1093/molbev/msn067

    Data source: http://www.atgc-montpellier.fr/models/

Usage:
    from simo.models.registry import load_model
    model = load_model("lg")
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
class LGConfig:
    """Configuration parameters for the LG model."""

    NUM_AMINO_ACIDS: int = 20
    ZERO_TOLERANCE: float = 1e-8
    BALANCE_TOLERANCE: float = 1e-8
    RECONSTRUCTION_TOLERANCE: float = 1e-10
    MIN_TIME: float = 1e-15
    MAX_TIME: float = 1000.0
    CACHE_SIZE: int = 128


class LGModelError(Exception):
    """Base exception for LG model errors."""
    pass


@register_model("lg")
class LGModel:
    """
    Le-Gascuel substitution model for amino acid evolution.

    Implements the SubstitutionModel protocol.
    """

    alphabet_size: int = 20

    def __init__(self, config: Optional[LGConfig] = None):
        """Initialize the LG model."""
        self.config = config or LGConfig()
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
        """Initialize the empirical data for the LG model."""
        # Amino acid order: A, R, N, D, C, Q, E, G, H, I, L, K, M, F, P, S, T, W, Y, V
        # (Standard Dayhoff order - same as WAG/JTT)

        # Equilibrium frequencies from Le & Gascuel (2008)
        # Source: http://www.atgc-montpellier.fr/download/datasets/models/lg_LG.PAML.txt
        # Precision: 6 decimal places (as published)
        raw_freqs = np.array([
            0.079066, 0.055941, 0.041977, 0.053052, 0.012937,
            0.040767, 0.071586, 0.057337, 0.022355, 0.062157,
            0.099081, 0.064600, 0.022951, 0.042302, 0.044040,
            0.061197, 0.053287, 0.012066, 0.034155, 0.069147
        ])

        # Normalize to ensure exact sum of 1.0 (original sums to 1.000001)
        self._pi_data = raw_freqs / raw_freqs.sum()

        # Empirical exchangeability parameters (upper triangle)
        # From Le & Gascuel (2008) - 190 values representing symmetric 20x20 matrix
        self._tri_counts = np.array([
            0.425093, 0.276818, 0.751878, 0.395144, 0.123954, 5.076149, 2.489084, 0.534551, 0.528768, 0.062556,
            0.969894, 2.807908, 1.695752, 0.523386, 0.084808, 1.038545, 0.363970, 0.541712, 5.243870, 0.003499,
            4.128591, 2.066040, 0.390192, 1.437645, 0.844926, 0.569265, 0.267959, 0.348847, 0.358858, 2.426601,
            4.509238, 0.927114, 0.640543, 4.813505, 0.423881, 0.311484, 0.149830, 0.126991, 0.191503, 0.010690,
            0.320627, 0.072854, 0.044265, 0.008705, 0.108882, 0.395337, 0.301848, 0.068427, 0.015076, 0.594007,
            0.582457, 0.069673, 0.044261, 0.366317, 4.145067, 0.536518, 6.326067, 2.145078, 0.282959, 0.013266,
            3.234294, 1.807177, 0.296636, 0.697264, 0.159069, 0.137500, 1.124035, 0.484133, 0.371004, 0.025548,
            0.893680, 1.672569, 0.173735, 0.139538, 0.442472, 4.273607, 6.312358, 0.656604, 0.253701, 0.052722,
            0.089525, 0.017416, 1.105251, 0.035855, 0.018811, 0.089586, 0.682139, 1.112727, 2.592692, 0.023918,
            1.798853, 1.177651, 0.332533, 0.161787, 0.394456, 0.075382, 0.624294, 0.419409, 0.196961, 0.508851,
            0.078281, 0.249060, 0.390322, 0.099849, 0.094464, 4.727182, 0.858151, 4.008358, 1.240275, 2.784478,
            1.223828, 0.611973, 1.739990, 0.990012, 0.064105, 0.182287, 0.748683, 0.346960, 0.361819, 1.338132,
            2.139501, 0.578987, 2.000679, 0.425860, 1.143480, 1.080136, 0.604545, 0.129836, 0.584262, 1.033739,
            0.302936, 1.136863, 2.020366, 0.165001, 0.571468, 6.472279, 0.180717, 0.593607, 0.045376, 0.029890,
            0.670128, 0.236199, 0.077852, 0.268491, 0.597054, 0.111660, 0.619632, 0.049906, 0.696175, 2.457121,
            0.095131, 0.248862, 0.140825, 0.218959, 0.314440, 0.612025, 0.135107, 1.165532, 0.257336, 0.120037,
            0.054679, 5.306834, 0.232523, 0.299648, 0.131932, 0.481306, 7.803902, 0.089613, 0.400547, 0.245841,
            3.151815, 2.547870, 0.170887, 0.083688, 0.037967, 1.959291, 0.210332, 0.245034, 0.076701, 0.119013,
            10.649107, 1.702745, 0.185202, 1.898718, 0.654683, 0.296501, 0.098369, 2.188158, 0.189510, 0.249313
        ], dtype=float)

        self._validate_data()

    def _validate_data(self) -> None:
        """Validate the empirical data."""
        n = self.config.NUM_AMINO_ACIDS
        expected_tri_count = n * (n - 1) // 2

        if len(self._pi_data) != n:
            raise LGModelError(f"Expected {n} amino acid frequencies, got {len(self._pi_data)}")

        if len(self._tri_counts) != expected_tri_count:
            raise LGModelError(f"Expected {expected_tri_count} substitution counts, got {len(self._tri_counts)}")

        if not np.isclose(self._pi_data.sum(), 1.0):
            raise LGModelError(f"Amino acid frequencies sum to {self._pi_data.sum():.6f}, expected 1.0")

        if np.any(self._pi_data <= 0):
            raise LGModelError("All amino acid frequencies must be positive")

        if np.any(self._tri_counts < 0):
            raise LGModelError("All substitution counts must be non-negative")

    def compute_model(self) -> None:
        """
        Compute the LG model components.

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
            raise LGModelError(f"Failed to compute LG model: {str(e)}") from e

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
            raise LGModelError(f"Invalid substitution rate: {rate}")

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
            raise LGModelError("Eigendecomposition reconstruction failed")

        # Check eigenvalue structure
        zero_evals = np.abs(eigenvalues) < self.config.ZERO_TOLERANCE
        neg_evals = eigenvalues < -self.config.ZERO_TOLERANCE

        if np.sum(zero_evals) != 1:
            raise LGModelError(f"Expected 1 zero eigenvalue, found {np.sum(zero_evals)}")

        if np.sum(neg_evals) != self.config.NUM_AMINO_ACIDS - 1:
            raise LGModelError(f"Expected {self.config.NUM_AMINO_ACIDS - 1} negative eigenvalues, found {np.sum(neg_evals)}")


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
            LGModelError: If time is invalid or model not computed
        """
        if not self._is_computed:
            self.compute_model()

        # Validate time parameter
        if not isinstance(t, (int, float)) or np.isnan(t) or np.isinf(t):
            raise LGModelError(f"Invalid time value: {t}")

        if t < 0:
            raise LGModelError(f"Time must be non-negative, got {t}")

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
        """Return True since LG model supports per-site rate scaling."""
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
            LGModelError: If rate_multiplier is non-positive or t is invalid
        """
        if rate_multiplier <= 0:
            raise LGModelError(f"rate_multiplier must be positive, got {rate_multiplier}")

        # Simply scale time and use existing transition probability method
        # This leverages all existing validation and caching
        scaled_time = t * rate_multiplier
        return self.transition_probability(scaled_time)

    def _validate_transition_matrix(self, P: np.ndarray) -> None:
        """Validate the transition probability matrix."""
        # Check row sums
        row_sums = P.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=self.config.ZERO_TOLERANCE):
            raise LGModelError(f"Transition matrix rows don't sum to 1.0: {row_sums}")

        # Check bounds
        if np.any(P < -self.config.ZERO_TOLERANCE) or np.any(P > 1.0 + self.config.ZERO_TOLERANCE):
            raise LGModelError("Transition matrix contains invalid probabilities")

    def validate_model_properties(self) -> Dict[str, bool]:
        """
        Validate all mathematical properties of the LG model.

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
        return "lg"

    def __repr__(self) -> str:
        """String representation of the LG model."""
        status = "computed" if self._is_computed else "not computed"
        return f"LGModel(status={status}, amino_acids={self.config.NUM_AMINO_ACIDS})"