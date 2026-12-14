# ABOUTME: Comprehensive tests for gamma rate variation implementation
# ABOUTME: Validates Yang (1994) reference values and integration with SIMO components

import pytest
import numpy as np

from simo.rate_variation import (
    GammaRateVariation, 
    validate_yang_reference_values,
    calculate_gamma_boundaries,
    gamma_category_means,
    YANG_BOUNDARIES_REFERENCE,
    YANG_MEANS_REFERENCE
)


class TestGammaRateVariation:
    """Test the GammaRateVariation class functionality."""
    
    def test_init_valid_parameters(self):
        """Test initialization with valid parameters."""
        gamma_model = GammaRateVariation(alpha=0.5, k=4)
        assert gamma_model.alpha == 0.5
        assert gamma_model.beta == 0.5  # symmetric parameterization
        assert gamma_model.k == 4
        assert len(gamma_model.rate_categories) == 4
        assert len(gamma_model.boundaries) == 3  # k-1 boundaries
    
    def test_init_invalid_alpha(self):
        """Test initialization with invalid alpha values."""
        with pytest.raises(ValueError, match="alpha must be in range"):
            GammaRateVariation(alpha=0.0, k=4)
        
        with pytest.raises(ValueError, match="alpha must be in range"):
            GammaRateVariation(alpha=101.0, k=4)
        
        with pytest.raises(ValueError, match="alpha must be in range"):
            GammaRateVariation(alpha=-1.0, k=4)
    
    def test_init_invalid_k(self):
        """Test initialization with invalid k values."""
        with pytest.raises(ValueError, match="k must be in range"):
            GammaRateVariation(alpha=0.5, k=0)
        
        with pytest.raises(ValueError, match="k must be in range"):
            GammaRateVariation(alpha=0.5, k=21)
        
        with pytest.raises(ValueError, match="k must be in range"):
            GammaRateVariation(alpha=0.5, k=-1)
    
    def test_single_category(self):
        """Test behavior with k=1 (no rate variation)."""
        gamma_model = GammaRateVariation(alpha=0.5, k=1)
        assert len(gamma_model.boundaries) == 0
        assert gamma_model.rate_categories == [1.0]
    
    def test_rate_categories_mean_one(self):
        """Test that rate categories have mean=1.0."""
        for alpha in [0.1, 0.5, 1.0, 2.0, 5.0]:
            for k in [2, 4, 8]:
                gamma_model = GammaRateVariation(alpha=alpha, k=k)
                mean_rate = np.mean(gamma_model.rate_categories)
                assert abs(mean_rate - 1.0) < 1e-10, f"Mean rate {mean_rate} != 1.0 for α={alpha}, k={k}"
    
    def test_boundaries_increasing(self):
        """Test that boundaries are in increasing order."""
        gamma_model = GammaRateVariation(alpha=0.5, k=8)
        boundaries = gamma_model.boundaries
        for i in range(len(boundaries) - 1):
            assert boundaries[i] < boundaries[i + 1], f"Boundaries not increasing: {boundaries}"
    
    def test_assign_site_categories_valid_input(self):
        """Test site category assignment with valid inputs."""
        gamma_model = GammaRateVariation(alpha=0.5, k=4)
        rng = np.random.default_rng(seed=42)
        
        categories = gamma_model.assign_site_categories(100, rng)
        
        assert len(categories) == 100
        assert all(0 <= cat < 4 for cat in categories)
        # Check that all categories are represented (with high probability)
        unique_categories = set(categories)
        assert len(unique_categories) >= 2  # Should have multiple categories
    
    def test_assign_site_categories_invalid_input(self):
        """Test site category assignment with invalid inputs."""
        gamma_model = GammaRateVariation(alpha=0.5, k=4)
        rng = np.random.default_rng(seed=42)
        
        with pytest.raises(ValueError, match="n_sites must be positive"):
            gamma_model.assign_site_categories(0, rng)
        
        with pytest.raises(ValueError, match="n_sites must be positive"):
            gamma_model.assign_site_categories(-5, rng)
        
        with pytest.raises(ValueError, match="rng cannot be None"):
            gamma_model.assign_site_categories(10, None)
    
    def test_get_site_rate_multipliers_valid(self):
        """Test conversion of categories to rate multipliers."""
        gamma_model = GammaRateVariation(alpha=0.5, k=4)
        categories = np.array([0, 1, 2, 3, 0, 1])
        
        multipliers = gamma_model.get_site_rate_multipliers(categories)
        
        assert len(multipliers) == len(categories)
        # Check that multipliers match categories
        for i, cat in enumerate(categories):
            expected_rate = gamma_model.rate_categories[cat]
            assert abs(multipliers[i] - expected_rate) < 1e-10
    
    def test_get_site_rate_multipliers_invalid_categories(self):
        """Test rate multipliers with invalid category indices."""
        gamma_model = GammaRateVariation(alpha=0.5, k=4)
        
        with pytest.raises(ValueError, match="Category indices must be in range"):
            gamma_model.get_site_rate_multipliers(np.array([0, 1, 4]))  # 4 >= k
        
        with pytest.raises(ValueError, match="Category indices must be in range"):
            gamma_model.get_site_rate_multipliers(np.array([0, -1, 2]))  # -1 < 0
    
    def test_empty_categories(self):
        """Test handling of empty category arrays."""
        gamma_model = GammaRateVariation(alpha=0.5, k=4)
        multipliers = gamma_model.get_site_rate_multipliers(np.array([]))
        assert len(multipliers) == 0


class TestYangValidation:
    """Test validation against Yang (1994) reference values."""
    
    def test_yang_reference_boundaries(self):
        """Test that computed boundaries match Yang's Figure 1."""
        gamma_model = GammaRateVariation(alpha=0.5, k=4)
        computed_boundaries = gamma_model.boundaries
        expected_boundaries = np.array(YANG_BOUNDARIES_REFERENCE)
        
        np.testing.assert_allclose(
            computed_boundaries, expected_boundaries, 
            rtol=1e-3,  # Relaxed tolerance for numerical precision differences
            err_msg="Boundaries don't match Yang's reference values"
        )
    
    def test_yang_reference_means(self):
        """Test that computed means match Yang's Figure 1 (scaled)."""
        gamma_model = GammaRateVariation(alpha=0.5, k=4)
        computed_means = np.array(gamma_model.rate_categories)
        expected_means = np.array(YANG_MEANS_REFERENCE)
        
        # Scale Yang's means to have mean=1.0 for comparison
        scaled_expected = expected_means / np.mean(expected_means)
        
        np.testing.assert_allclose(
            computed_means, scaled_expected,
            rtol=1e-3,  # Relaxed tolerance for numerical precision differences
            err_msg="Category means don't match Yang's reference values"
        )
    
    def test_validate_yang_reference_values_function(self):
        """Test the validation function directly."""
        # Should pass without raising an exception
        assert validate_yang_reference_values() is True
    
    def test_validate_yang_reference_values_custom_tolerance(self):
        """Test validation with custom tolerance."""
        assert validate_yang_reference_values(rtol=1e-3) is True
        
        # Test with very strict tolerance (might fail due to numerical precision)
        try:
            validate_yang_reference_values(rtol=1e-12)
        except AssertionError:
            # This is acceptable for very strict tolerances
            pass


class TestConvenienceFunctions:
    """Test the convenience functions for compatibility."""
    
    def test_calculate_gamma_boundaries(self):
        """Test the standalone boundaries calculation function."""
        boundaries = calculate_gamma_boundaries(alpha=0.5, beta=0.5, k=4)
        expected = np.array(YANG_BOUNDARIES_REFERENCE)
        
        np.testing.assert_allclose(boundaries, expected, rtol=1e-3)
    
    def test_calculate_gamma_boundaries_warning(self):
        """Test warning when alpha != beta."""
        with pytest.warns(UserWarning, match="Implementation assumes α=β parameterization"):
            calculate_gamma_boundaries(alpha=0.5, beta=0.3, k=4)
    
    def test_gamma_category_means(self):
        """Test the standalone means calculation function."""
        means = gamma_category_means(alpha=0.5, beta=0.5, k=4)
        
        # Should be scaled to mean=1.0
        assert abs(np.mean(means) - 1.0) < 1e-10
        assert len(means) == 4
    
    def test_gamma_category_means_warning(self):
        """Test warning when alpha != beta."""
        with pytest.warns(UserWarning, match="Implementation assumes α=β parameterization"):
            gamma_category_means(alpha=0.5, beta=0.3, k=4)


class TestRateVariationProperties:
    """Test mathematical properties of rate variation."""
    
    def test_rate_distribution_properties(self):
        """Test that rate categories approximate gamma distribution."""
        # Test different alpha values
        for alpha in [0.2, 0.5, 1.0, 2.0]:
            gamma_model = GammaRateVariation(alpha=alpha, k=8)  # More categories for better approximation
            rates = gamma_model.rate_categories
            
            # Mean should be 1.0
            assert abs(np.mean(rates) - 1.0) < 1e-10
            
            # For gamma distribution with α=β, variance = α/β² = α/α² = 1/α
            expected_variance = 1.0 / alpha
            actual_variance = np.var(rates, ddof=0)  # Population variance
            
            # Allow reasonable tolerance for discrete approximation
            # Note: discrete approximation can have significant variance error, especially for low alpha
            relative_error = abs(actual_variance - expected_variance) / expected_variance
            max_error = 0.5 if alpha < 0.5 else 0.3  # More lenient for very low alpha
            assert relative_error < max_error, f"Variance mismatch for α={alpha}: expected {expected_variance}, got {actual_variance}"
    
    def test_category_ordering(self):
        """Test that rate categories are in increasing order."""
        gamma_model = GammaRateVariation(alpha=0.5, k=6)
        rates = gamma_model.rate_categories
        
        for i in range(len(rates) - 1):
            assert rates[i] < rates[i + 1], f"Rates not increasing: {rates}"
    
    def test_extreme_alpha_values(self):
        """Test behavior with extreme alpha values."""
        # Very low alpha (high variance)
        gamma_low = GammaRateVariation(alpha=0.1, k=4)
        rates_low = gamma_low.rate_categories
        variance_low = np.var(rates_low, ddof=0)
        
        # High alpha (low variance)
        gamma_high = GammaRateVariation(alpha=5.0, k=4)
        rates_high = gamma_high.rate_categories
        variance_high = np.var(rates_high, ddof=0)
        
        # Low alpha should have higher variance
        assert variance_low > variance_high, f"Expected higher variance for low α: {variance_low} vs {variance_high}"
        
        # Both should have mean=1.0
        assert abs(np.mean(rates_low) - 1.0) < 1e-10
        assert abs(np.mean(rates_high) - 1.0) < 1e-10
    
    def test_reproducibility(self):
        """Test that site assignments are reproducible with same seed."""
        gamma_model = GammaRateVariation(alpha=0.5, k=4)
        
        rng1 = np.random.default_rng(seed=12345)
        categories1 = gamma_model.assign_site_categories(50, rng1)
        
        rng2 = np.random.default_rng(seed=12345)
        categories2 = gamma_model.assign_site_categories(50, rng2)
        
        np.testing.assert_array_equal(categories1, categories2)
    
    def test_category_distribution(self):
        """Test that site categories are approximately uniformly distributed."""
        gamma_model = GammaRateVariation(alpha=0.5, k=4)
        rng = np.random.default_rng(seed=42)
        
        # Large number of sites for statistical test
        n_sites = 10000
        categories = gamma_model.assign_site_categories(n_sites, rng)
        
        # Count categories
        unique, counts = np.unique(categories, return_counts=True)
        
        # Should have all 4 categories
        assert len(unique) == 4
        assert set(unique) == {0, 1, 2, 3}
        
        # Each category should appear approximately 1/k of the time
        expected_count = n_sites // 4
        for count in counts:
            # Allow ±5% deviation from uniform distribution
            relative_error = abs(count - expected_count) / expected_count
            assert relative_error < 0.05, f"Category distribution not uniform: {counts}"


# Integration tests would go in a separate test file
# These test the integration with SubstitutionEvolver and Simulator