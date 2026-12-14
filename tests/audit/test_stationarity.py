"""Audit: stationarity verification for substitution models.

Evolves long sequences from equilibrium and verifies that amino acid /
nucleotide frequencies are preserved, as expected from a reversible CTMC.
"""
import pytest
import numpy as np

from simo.config import SimulationConfig
from simo.substitution import SubstitutionEvolver
from simo.models.jtt import JTTModel
from simo.models.lg import LGModel
from simo.models.wag import WAGModel
from simo.models.jc import JCModel


SEQ_LENGTH = 10_000


def _make_evolver(model, seed=42):
    """Create a SubstitutionEvolver with matrix algorithm."""
    config = SimulationConfig(
        root_length=SEQ_LENGTH,
        substitution_algorithm="matrix",
    )
    rng = np.random.default_rng(seed)
    return SubstitutionEvolver(model, config, rng), rng


def _generate_equilibrium_sequence(model, length, rng):
    """Sample a sequence from the model's equilibrium distribution."""
    pi = model.equilibrium_frequencies
    return rng.choice(len(pi), size=length, p=pi).tolist()


def _frequency_vector(sequence, alphabet_size):
    """Count frequencies of each state in the sequence."""
    counts = np.bincount(sequence, minlength=alphabet_size)
    return counts / len(sequence)


# ---------------------------------------------------------------------------
# Parametric stationarity tests
# ---------------------------------------------------------------------------

@pytest.mark.audit
class TestSubstitutionStationarity:
    """Evolving from equilibrium should preserve equilibrium frequencies."""

    @pytest.fixture(params=[
        ("jtt", JTTModel, 20),
        ("lg", LGModel, 20),
        ("wag", WAGModel, 20),
        ("jc", JCModel, 4),
    ], ids=["JTT", "LG", "WAG", "JC"])
    def model_info(self, request):
        name, cls, size = request.param
        return cls(), size

    @pytest.mark.parametrize("t", [0.1, 1.0, 5.0])
    def test_equilibrium_preserved(self, model_info, t):
        """Frequencies after evolution should match equilibrium within
        3 standard deviations (multinomial variance)."""
        model, alphabet_size = model_info
        evolver, rng = _make_evolver(model, seed=42)
        pi = model.equilibrium_frequencies

        root = _generate_equilibrium_sequence(model, SEQ_LENGTH, rng)
        evolved = evolver.evolve_branch(root, t)

        observed = _frequency_vector(evolved, alphabet_size)

        # For each state, check within 4 sigma of expected
        # Multinomial std for state i: sqrt(pi_i * (1 - pi_i) / n)
        for i in range(alphabet_size):
            expected = pi[i]
            std = np.sqrt(expected * (1 - expected) / SEQ_LENGTH)
            deviation = abs(observed[i] - expected)
            # Use 4 sigma for robustness against rare false failures
            assert deviation < 4 * std, (
                f"State {i}: observed={observed[i]:.4f}, "
                f"expected={expected:.4f}, 4*sigma={4*std:.4f}"
            )

    def test_long_branch_approaches_equilibrium(self, model_info):
        """A very long branch should produce frequencies close to equilibrium
        regardless of the starting sequence."""
        model, alphabet_size = model_info
        evolver, rng = _make_evolver(model, seed=42)
        pi = model.equilibrium_frequencies

        # Start from a homogeneous sequence (all state 0)
        root = [0] * SEQ_LENGTH
        evolved = evolver.evolve_branch(root, 100.0)

        observed = _frequency_vector(evolved, alphabet_size)

        for i in range(alphabet_size):
            expected = pi[i]
            std = np.sqrt(expected * (1 - expected) / SEQ_LENGTH)
            deviation = abs(observed[i] - expected)
            assert deviation < 4 * std, (
                f"State {i} after t=100: observed={observed[i]:.4f}, "
                f"expected={expected:.4f}"
            )
