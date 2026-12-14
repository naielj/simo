"""Dispatch tests for configured substitution algorithms."""

from unittest.mock import MagicMock

import numpy as np

from simo.config import SimulationConfig
from simo.substitution import SubstitutionEvolver


class _MatrixDispatchModel:
    """Tiny model that makes matrix dispatch observable."""

    alphabet_size = 2
    name = "matrix-dispatch-test"
    supports_rate_variation = True
    equilibrium_frequencies = np.array([0.5, 0.5])
    rate_matrix = np.array([
        [-1.0, 1.0],
        [1.0, -1.0],
    ])

    def transition_probability(self, t: float) -> np.ndarray:
        return np.array([
            [0.0, 1.0],
            [1.0, 0.0],
        ])

    def transition_probability_with_rate(
        self,
        t: float,
        rate_multiplier: float,
    ) -> np.ndarray:
        return self.transition_probability(t * rate_multiplier)


class _GillespieDispatchModel:
    """Tiny model that fails if the matrix transition path is used."""

    alphabet_size = 2
    name = "gillespie-dispatch-test"
    supports_rate_variation = True
    equilibrium_frequencies = np.array([0.5, 0.5])
    rate_matrix = np.array([
        [-1.0, 1.0],
        [1.0, -1.0],
    ])

    def transition_probability(self, t: float) -> np.ndarray:
        raise AssertionError("gillespie dispatch should not call P(t)")

    def transition_probability_with_rate(
        self,
        t: float,
        rate_multiplier: float,
    ) -> np.ndarray:
        raise AssertionError("gillespie dispatch should not call P(t)")


def test_matrix_algorithm_dispatches_to_matrix_sampler() -> None:
    """Configured matrix mode should use P(t)-based categorical sampling."""
    config = SimulationConfig(
        enable_substitutions=True,
        substitution_algorithm="matrix",
        sequence_type="protein",
    )
    rng = MagicMock(spec=np.random.Generator)
    rng.random.return_value = np.array([0.5, 0.5])
    evolver = SubstitutionEvolver(_MatrixDispatchModel(), config, rng)

    assert evolver.evolve_branch([0, 1], 0.1) == [1, 0]


def test_gillespie_algorithm_dispatches_without_matrix_transition() -> None:
    """Configured Gillespie mode should not call the matrix transition method."""
    config = SimulationConfig(
        enable_substitutions=True,
        substitution_algorithm="gillespie",
        sequence_type="protein",
    )
    rng = np.random.default_rng(1)
    evolver = SubstitutionEvolver(_GillespieDispatchModel(), config, rng)

    assert evolver.evolve_branch([0, 1], 0.0) == [0, 1]
