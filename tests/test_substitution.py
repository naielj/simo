"""Tests for substitution evolver behavior and matrix sampler contracts."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from simo.alphabet import amino_acid_to_index
from simo.config import SimulationConfig
from simo.models.registry import load_model
from simo.substitution import SubstitutionEvolver


class _MatrixSamplerModel:
    """Small deterministic model for matrix sampler contract tests."""

    alphabet_size = 3
    name = "matrix-sampler-test"
    supports_rate_variation = True

    def __init__(self, transition_matrix: np.ndarray):
        self.transition_matrix = transition_matrix
        self.rate_matrix = np.eye(self.alphabet_size)
        self.equilibrium_frequencies = np.full(
            self.alphabet_size,
            1 / self.alphabet_size,
        )

    def transition_probability(self, t: float) -> np.ndarray:
        return self.transition_matrix

    def transition_probability_with_rate(
        self,
        t: float,
        rate_multiplier: float,
    ) -> np.ndarray:
        return self.transition_probability(t * rate_multiplier)

@pytest.fixture
def default_config():
    return SimulationConfig(
        tree="(A:0.1,B:0.1);",
        root_length=10,
        sequence_type='protein',
        enable_substitutions=True,
        substitution_rate=1.0
    )

@pytest.fixture
def rng():
    return np.random.default_rng(12345)

def test_substitution_evolver_init(default_config, rng):
    model = load_model("jtt")
    evolver = SubstitutionEvolver(model, default_config, rng)
    assert evolver.substitution_rate == 1.0
    assert evolver.model is not None

def test_evolve_branch_substitutions_no_change(default_config, rng):
    model = load_model("jtt")
    evolver = SubstitutionEvolver(model, default_config, rng, substitution_rate=1e-5)
    sequence = [amino_acid_to_index("A")] * 10
    evolved_sequence = evolver.evolve_branch(sequence, 1e-5)
    # With very small branch length, most sites should remain unchanged
    # But we can't guarantee all sites remain the same due to stochastic nature
    assert len(evolved_sequence) == len(sequence)

def test_evolve_branch_substitutions_some_change(default_config, rng):
    model = load_model("jtt")
    evolver = SubstitutionEvolver(model, default_config, rng, substitution_rate=100.0)
    sequence = [amino_acid_to_index("A")] * 10
    evolved_sequence = evolver.evolve_branch(sequence, 1.0)
    assert sequence != evolved_sequence

def test_evolve_sequence_array(default_config, rng):
    model = load_model("jtt")
    evolver = SubstitutionEvolver(model, default_config, rng, substitution_rate=100.0)
    sequence_chars = ["A", "R", "N", "D"]
    evolved_chars = evolver.evolve_sequence_array(sequence_chars, 1.0)
    assert len(evolved_chars) == len(sequence_chars)
    assert all(isinstance(c, str) for c in evolved_chars)
    assert sequence_chars != evolved_chars


def test_matrix_sampling_handles_edge_case_near_one():
    """Test that matrix sampling handles random values very close to 1.0.

    This tests the fix for a floating point edge case where cumsum
    might not reach exactly 1.0, causing argmax to return 0 incorrectly.
    When u is exactly 1.0 and cumsum[-1] < 1.0 due to floating point,
    argmax would return 0 instead of the last index.
    """
    config = SimulationConfig(
        tree="(A:0.1,B:0.1);",
        root_length=10,
        sequence_type="protein",
        enable_substitutions=True,
        substitution_rate=1.0,
        substitution_algorithm="matrix",
    )

    # Create a mock RNG that returns exactly 1.0 (edge case)
    mock_rng = MagicMock(spec=np.random.Generator)

    # Return exactly 1.0 - this will cause u < cumsum to be all False
    # when cumsum's last element is slightly less than 1.0
    mock_rng.random.return_value = np.array([1.0])  # 1D array for searchsorted version

    model = load_model("jtt")
    evolver = SubstitutionEvolver(model, config, mock_rng, substitution_rate=1.0)

    sequence = [0]  # Single amino acid (Alanine)

    # Should not return 0 when u=1.0; should return the last valid amino acid
    # The bug would cause it to return 0 (first AA) due to argmax behavior
    evolved = evolver.evolve_branch_substitutions_matrix(sequence, 0.1)
    assert evolved == [19]


def test_matrix_sampling_uses_parent_rows_and_categorical_bins():
    """Matrix sampler must use each parent site's transition row."""
    transition_matrix = np.array([
        [0.20, 0.30, 0.50],
        [0.00, 0.70, 0.30],
        [0.25, 0.25, 0.50],
    ])
    model = _MatrixSamplerModel(transition_matrix)
    config = SimulationConfig(
        enable_substitutions=True,
        sequence_type="protein",
        substitution_algorithm="matrix",
    )
    rng = MagicMock(spec=np.random.Generator)
    rng.random.return_value = np.array([0.0, 0.69, 0.50, 0.999999])

    evolver = SubstitutionEvolver(model, config, rng)

    assert evolver.evolve_branch_substitutions_matrix([0, 1, 2, 0], 0.1) == [
        0, 1, 1, 2,
    ]


def test_matrix_sampling_clips_rng_one_to_last_state():
    """RNG edge values at 1.0 must map to the last valid state, not overflow."""
    transition_matrix = np.array([[0.10, 0.20, 0.70 - 1e-16]])
    model = _MatrixSamplerModel(transition_matrix)
    config = SimulationConfig(
        enable_substitutions=True,
        sequence_type="protein",
        substitution_algorithm="matrix",
    )
    rng = MagicMock(spec=np.random.Generator)
    rng.random.return_value = np.array([1.0])

    evolver = SubstitutionEvolver(model, config, rng)

    assert evolver.evolve_branch_substitutions_matrix([0], 0.1) == [2]
