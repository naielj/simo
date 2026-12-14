"""Protocol definition for substitution models in phylogenetic simulations.

Defines minimal interface for time-homogeneous substitution models over fixed alphabets.
"""
from __future__ import annotations
from typing import Protocol
import numpy as np


class SubstitutionModel(Protocol):
    """Interface for a time-homogeneous substitution model over a fixed alphabet.
    
    This protocol defines the minimal interface that all substitution models
    must implement to be compatible with SIMO's substitution evolution system.
    Models implementing this interface can be used interchangeably in the
    simulation pipeline.
    
    The protocol enforces a contract without forcing inheritance, making it
    easy to test with mock implementations and integrate diverse model types.
    """
    
    alphabet_size: int  # e.g., 20 for amino acids, 4 for DNA

    @property
    def rate_matrix(self) -> np.ndarray:
        """Return the instantaneous rate matrix Q.

        Returns:
            Rate matrix of shape (alphabet_size, alphabet_size).
            Rows must sum to zero.
        """
        ...

    @property
    def equilibrium_frequencies(self) -> np.ndarray:
        """Return the equilibrium state frequencies.

        Returns:
            Array of shape (alphabet_size,) summing to 1.0.
        """
        ...

    @property
    def name(self) -> str:
        """Return the canonical name of this substitution model.
        
        Returns:
            Model name in lowercase (e.g., 'jtt', 'wag', 'lg')
        """
        ...
    
    def transition_probability(self, t: float) -> np.ndarray:
        """Return the transition probability matrix P(t) for evolutionary time t.
        
        Args:
            t: Evolutionary time (must be non-negative)
            
        Returns:
            Transition probability matrix of shape (alphabet_size, alphabet_size).
            Each row must be a valid probability distribution (sums to 1.0).
            P[i,j] represents the probability of state i transitioning to state j
            over time t.
            
        Raises:
            ValueError: If t is negative or otherwise invalid
            
        Notes:
            - The matrix must be row-stochastic (each row sums to 1.0)
            - All entries must be non-negative probabilities
            - For t=0, should return the identity matrix
            - Implementation may cache results for performance
        """
        ...
    
    @property
    def supports_rate_variation(self) -> bool:
        """Return True if model supports per-site rate scaling.
        
        Default implementation returns True. Models that don't support
        rate variation should override this to return False.
        
        Returns:
            True if model can handle per-site rate multipliers
        """
        return True
    
    def transition_probability_with_rate(self, t: float, rate_multiplier: float) -> np.ndarray:
        """Return P(t * rate_multiplier) for rate-heterogeneous evolution.
        
        Default implementation simply scales time by the rate multiplier.
        Models can override this for more efficient rate-specific calculations.
        
        Args:
            t: Base evolutionary time
            rate_multiplier: Site-specific rate multiplier (positive)
            
        Returns:
            Transition probability matrix P(t * rate_multiplier)
            
        Raises:
            ValueError: If rate_multiplier is non-positive or t is negative
        """
        if rate_multiplier <= 0:
            raise ValueError("rate_multiplier must be positive")
        return self.transition_probability(t * rate_multiplier)