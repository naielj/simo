"""Discrete gamma rate variation for phylogenetic substitution models.

Implements Yang (1994) k-category approximation with equal probabilities.
"""
from __future__ import annotations
import numpy as np
from typing import List
from scipy.stats import chi2
from scipy.special import gammainc

# Constants for validation
MIN_GAMMA_ALPHA = 0.01
MAX_GAMMA_ALPHA = 100.0
MIN_GAMMA_CATEGORIES = 1
MAX_GAMMA_CATEGORIES = 20

# Yang's reference values for validation (α=β=0.5, k=4)
YANG_BOUNDARIES_REFERENCE = [0.1015, 0.4549, 1.3233]
YANG_MEANS_REFERENCE = [0.0334, 0.2519, 0.8203, 2.8944]

class GammaRateVariation:
    """
    Discrete gamma rate variation model following Yang (1994).
    
    Implements k-category approximation of continuous gamma distribution
    with equal probability 1/k per category. Rate categories are scaled
    to have mean=1.0 to preserve evolutionary time scaling.
    """
    
    def __init__(self, alpha: float, k: int = 4):
        """
        Initialize gamma rate variation with k categories.
        
        Args:
            alpha: Shape parameter of gamma distribution (α=β for symmetric parameterization)
            k: Number of discrete categories (default: 4)
            
        Raises:
            ValueError: If parameters are outside valid ranges
        """
        if alpha <= MIN_GAMMA_ALPHA or alpha > MAX_GAMMA_ALPHA:
            raise ValueError(f"alpha must be in range ({MIN_GAMMA_ALPHA}, {MAX_GAMMA_ALPHA}], got {alpha}")
        if k < MIN_GAMMA_CATEGORIES or k > MAX_GAMMA_CATEGORIES:
            raise ValueError(f"k must be in range [{MIN_GAMMA_CATEGORIES}, {MAX_GAMMA_CATEGORIES}], got {k}")
            
        self.alpha = alpha
        self.beta = alpha  # Yang's symmetric parameterization (α=β)
        self.k = k
        
        # Pre-compute rate categories and boundaries
        self.boundaries = self._calculate_boundaries()
        self.rate_categories = self._calculate_category_means()
        
    def _calculate_boundaries(self) -> np.ndarray:
        """
        Calculate boundaries for k gamma rate categories using chi-square distribution.
        
        Uses Yang's equation (9): z_G(p;α,β) = z_χ²(p;2α)/(2β)
        
        Returns:
            Array of k-1 boundary values separating categories
        """
        if self.k == 1:
            return np.array([])
            
        # Probabilities for k equal-probability categories
        probs = np.arange(1, self.k) / self.k
        
        # Chi-square percentile points with 2α degrees of freedom
        chi2_values = chi2.ppf(probs, df=2 * self.alpha)
        
        # Convert to gamma boundaries using equation (9)
        boundaries = chi2_values / (2 * self.beta)
        
        return boundaries
    
    def _calculate_category_means(self) -> List[float]:
        """
        Calculate mean rates for each discrete category.
        
        Uses incomplete gamma functions to compute conditional expectations
        within each category interval.
        
        Returns:
            List of mean rates scaled to have overall mean=1.0
        """
        if self.k == 1:
            return [1.0]
            
        # Category boundaries including 0 and infinity
        bounds = np.concatenate(([0.0], self.boundaries, [np.inf]))
        
        # Calculate raw category means
        raw_means = []
        for i in range(self.k):
            lower_bound = bounds[i]
            upper_bound = bounds[i + 1]
            mean = self._gamma_slice_mean(lower_bound, upper_bound)
            raw_means.append(mean)
        
        # Scale means to have overall mean=1.0
        overall_mean = sum(raw_means) / len(raw_means)
        scaled_means = [mean / overall_mean for mean in raw_means]
        
        return scaled_means
    
    def _gamma_slice_mean(self, a: float, b: float) -> float:
        """
        Compute conditional expectation of gamma distribution in interval [a, b].
        
        Uses incomplete gamma functions: E[X|a ≤ X ≤ b] = (α/β) * ΔI(α+1) / ΔI(α)
        where ΔI(s) = I(βb,s) - I(βa,s) and I(x,s) = γ(s,x)/Γ(s)
        
        Args:
            a: Lower bound of interval
            b: Upper bound of interval
            
        Returns:
            Conditional expectation within the interval
        """
        # Handle infinite upper bound
        if b == np.inf:
            upper_incomplete_alpha = 1.0
            upper_incomplete_alpha_plus_1 = 1.0
        else:
            upper_incomplete_alpha = gammainc(self.alpha, self.beta * b)
            upper_incomplete_alpha_plus_1 = gammainc(self.alpha + 1, self.beta * b)
        
        # Lower bound incomplete gamma ratios
        lower_incomplete_alpha = gammainc(self.alpha, self.beta * a)
        lower_incomplete_alpha_plus_1 = gammainc(self.alpha + 1, self.beta * a)
        
        # Differences in incomplete gamma ratios
        delta_alpha = upper_incomplete_alpha - lower_incomplete_alpha
        delta_alpha_plus_1 = upper_incomplete_alpha_plus_1 - lower_incomplete_alpha_plus_1
        
        if delta_alpha <= 0:
            return 0.0  # Degenerate case
        
        # Conditional expectation formula
        conditional_mean = (self.alpha / self.beta) * (delta_alpha_plus_1 / delta_alpha)
        
        return conditional_mean
    
    def get_rate_categories(self) -> List[float]:
        """
        Return k rate multipliers scaled to mean=1.0.
        
        Returns:
            List of rate multipliers for each category
        """
        return self.rate_categories.copy()
    
    def assign_site_categories(self, n_sites: int, rng: np.random.Generator) -> np.ndarray:
        """
        Randomly assign rate categories to sites with equal probability.
        
        Args:
            n_sites: Number of sites to assign categories to
            rng: Random number generator for reproducible assignment
            
        Returns:
            Array of category indices (0 to k-1) for each site
        """
        if n_sites <= 0:
            raise ValueError("n_sites must be positive")
        if rng is None:
            raise ValueError("rng cannot be None")
            
        # Uniform random assignment of categories
        categories = rng.choice(self.k, size=n_sites)
        
        return categories
    
    def get_site_rate_multipliers(self, site_categories: np.ndarray) -> np.ndarray:
        """
        Convert site category indices to actual rate multipliers.
        
        Args:
            site_categories: Array of category indices (0 to k-1)
            
        Returns:
            Array of rate multipliers for each site
        """
        if len(site_categories) == 0:
            return np.array([])
            
        # Validate category indices
        if np.any(site_categories < 0) or np.any(site_categories >= self.k):
            raise ValueError(f"Category indices must be in range [0, {self.k-1}]")
        
        # Map categories to rate multipliers
        rate_multipliers = np.array([self.rate_categories[cat] for cat in site_categories])
        
        return rate_multipliers


def validate_yang_reference_values(alpha: float = 0.5, k: int = 4, rtol: float = 1e-3) -> bool:
    """
    Validate implementation against Yang's published reference values.
    
    Args:
        alpha: Gamma shape parameter (default: 0.5 from Yang's Figure 1)
        k: Number of categories (default: 4)
        rtol: Relative tolerance for comparison
        
    Returns:
        True if implementation matches Yang's values within tolerance
        
    Raises:
        AssertionError: If values don't match reference within tolerance
    """
    gamma_model = GammaRateVariation(alpha, k)
    
    # Validate boundaries
    computed_boundaries = gamma_model.boundaries
    expected_boundaries = np.array(YANG_BOUNDARIES_REFERENCE)
    
    boundaries_match = np.allclose(computed_boundaries, expected_boundaries, rtol=rtol)
    if not boundaries_match:
        raise AssertionError(
            f"Boundary mismatch: computed {computed_boundaries}, "
            f"expected {expected_boundaries}"
        )
    
    # Validate category means  
    computed_means = gamma_model.rate_categories
    expected_means = np.array(YANG_MEANS_REFERENCE)
    
    # Scale Yang's means to have mean=1.0 for comparison
    scaled_expected = expected_means / np.mean(expected_means)
    
    means_match = np.allclose(computed_means, scaled_expected, rtol=rtol)
    if not means_match:
        raise AssertionError(
            f"Category means mismatch: computed {computed_means}, "
            f"expected (scaled) {scaled_expected}"
        )
    
    return True


# Convenience functions for direct usage
def calculate_gamma_boundaries(alpha: float, beta: float, k: int) -> np.ndarray:
    """
    Calculate boundaries for k gamma rate categories.
    
    Args:
        alpha: Shape parameter of gamma distribution
        beta: Rate parameter of gamma distribution  
        k: Number of categories
        
    Returns:
        Array of k-1 boundary values
    """
    if alpha != beta:
        # For general case, create temporary GammaRateVariation instance
        # Note: This implementation assumes α=β (Yang's symmetric parameterization)
        import warnings
        warnings.warn("Implementation assumes α=β parameterization. Using α for both parameters.")
    
    gamma_model = GammaRateVariation(alpha, k)
    return gamma_model.boundaries


def gamma_category_means(alpha: float, beta: float, k: int) -> List[float]:
    """
    Calculate mean rates for each discrete category.
    
    Args:
        alpha: Shape parameter of gamma distribution
        beta: Rate parameter of gamma distribution
        k: Number of categories
        
    Returns:
        List of mean rates scaled to have overall mean=1.0
    """
    if alpha != beta:
        import warnings
        warnings.warn("Implementation assumes α=β parameterization. Using α for both parameters.")
    
    gamma_model = GammaRateVariation(alpha, k)
    return gamma_model.rate_categories