"""Tests for truncated Zipf indel-length sampling."""

import numpy as np
import pytest
from scipy.stats import chisquare

from simo.config import SimulationConfig
from simo.evolve import SequenceEvolver


def _truncated_zipf_pmf(alpha: float, truncation: int) -> np.ndarray:
    values = np.arange(1, truncation + 1, dtype=np.float64)
    weights = values ** (-alpha)
    return weights / weights.sum()


def _truncated_zipf_mean_and_variance(
    alpha: float,
    truncation: int,
) -> tuple[float, float]:
    values = np.arange(1, truncation + 1, dtype=np.float64)
    pmf = _truncated_zipf_pmf(alpha, truncation)
    mean = float(np.dot(values, pmf))
    variance = float(np.dot((values - mean) ** 2, pmf))
    return mean, variance


@pytest.fixture
def default_config():
    return SimulationConfig(
        zipf_alpha=1.7,
        truncation=50,
        random_seed=42,
    )


@pytest.fixture
def evolver(default_config):
    rng = np.random.default_rng(seed=42)
    return SequenceEvolver(default_config, rng)


def test_zipf_truncation(evolver):
    """Test that generated values never exceed truncation"""
    for _ in range(1000):
        value = evolver._generate_zipf()
        assert value <= evolver.config.truncation
        assert value >= 1


@pytest.mark.statistical
def test_zipf_distribution_matches_truncated_pmf(evolver):
    """Sampled lengths should match the exact truncated Zipf PMF."""
    n_samples = 20000
    evolver.rng = np.random.default_rng(42)
    samples = np.array([evolver._generate_zipf() for _ in range(n_samples)])

    counts = np.bincount(
        samples,
        minlength=evolver.config.truncation + 1,
    )[1:]
    expected = n_samples * _truncated_zipf_pmf(
        evolver.config.zipf_alpha,
        evolver.config.truncation,
    )
    _, p_value = chisquare(counts, f_exp=expected)

    assert p_value > 0.001


@pytest.mark.statistical
@pytest.mark.parametrize(
    "alpha,truncation",
    [
        (1.5, 30),
        (2.0, 30),
        (3.0, 30),
    ],
)
def test_different_parameters_match_expected_mean(alpha, truncation):
    """Different Zipf parameters should produce the exact truncated mean."""
    config = SimulationConfig(
        zipf_alpha=alpha,
        truncation=truncation,
        random_seed=42,
    )
    rng = np.random.default_rng(seed=42)
    evolver = SequenceEvolver(config, rng)

    n_samples = 20000
    samples = np.array([evolver._generate_zipf() for _ in range(n_samples)])
    observed_mean = float(np.mean(samples))
    expected_mean, expected_variance = _truncated_zipf_mean_and_variance(
        alpha,
        truncation,
    )
    standard_error = np.sqrt(expected_variance / n_samples)

    assert abs(observed_mean - expected_mean) < 5 * standard_error
    assert int(samples.max()) <= truncation


@pytest.mark.parametrize(
    "alpha,truncation",
    [
        (0.5, 50),  # alpha too small
        (1.7, 0),  # truncation too small
        (-1.7, 50),  # negative alpha
        (1.7, -50),  # negative truncation
    ],
)
def test_invalid_parameters(alpha, truncation):
    """Test that invalid parameters raise appropriate errors"""
    with pytest.raises(ValueError):
        SimulationConfig(
            zipf_alpha=alpha,
            truncation=truncation,
        )
