"""Unit tests for SubstitutionPhase.evolve_tree() branch length validation."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from simo.config import SimulationConfig
from simo.phases.substitution_phase import SubstitutionPhase
from simo.tree import Node


@pytest.fixture
def substitution_phase():
    config = SimulationConfig()
    rng = np.random.default_rng(42)
    return SubstitutionPhase(config, rng)


@pytest.fixture
def mock_evolver():
    evolver = MagicMock()
    evolver.evolve_branch.return_value = [0, 1, 2]
    return evolver


class TestEvolveTreeBranchLength:
    """Tests for branch length handling in SubstitutionPhase.evolve_tree()."""

    def test_negative_branch_length_raises(self, substitution_phase, mock_evolver):
        """Negative branch lengths must raise ValueError, not be silently ignored."""
        root = Node(name="root")
        child = Node(name="A")
        root.children = [child]
        child.parent = root
        child.distance_to_parent = -0.5

        parent_sequence = [0, 1, 2, 3]

        with pytest.raises(ValueError, match="non-negative"):
            substitution_phase.evolve_tree(root, parent_sequence, mock_evolver)

    def test_zero_branch_length_copies_parent(self, substitution_phase, mock_evolver):
        """Zero branch length should copy parent sequence without calling the evolver."""
        root = Node(name="A")
        root.distance_to_parent = 0.0

        parent_sequence = [5, 10, 15]

        result = substitution_phase.evolve_tree(root, parent_sequence, mock_evolver)

        assert result == {"A": [5, 10, 15]}
        mock_evolver.evolve_branch.assert_not_called()

    def test_none_branch_length_copies_parent(self, substitution_phase, mock_evolver):
        """None branch length (root node) should copy parent sequence."""
        root = Node(name="A")
        root.distance_to_parent = None

        parent_sequence = [1, 2, 3]

        result = substitution_phase.evolve_tree(root, parent_sequence, mock_evolver)

        assert result == {"A": [1, 2, 3]}
        mock_evolver.evolve_branch.assert_not_called()
