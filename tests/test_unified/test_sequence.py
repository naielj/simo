# ABOUTME: Unit tests for EvolvingSequence dataclass.
# ABOUTME: Tests insert, delete, copy operations and edge cases.

import numpy as np
import pytest

from simo.unified.sequence import EvolvingSequence


class TestEvolvingSequenceCreation:
    """Tests for EvolvingSequence creation methods."""

    def test_create_from_lists(self) -> None:
        """Test creation from position and AA lists."""
        seq = EvolvingSequence.create([0, 1, 2], [5, 10, 15])

        assert len(seq) == 3
        assert seq.positions == [0, 1, 2]
        assert list(seq.aa_indices) == [5, 10, 15]

    def test_create_copies_input_lists(self) -> None:
        """Test that create makes copies of input lists."""
        positions = [0, 1, 2]
        aa_indices = [5, 10, 15]
        seq = EvolvingSequence.create(positions, aa_indices)

        # Modify originals
        positions.append(99)
        aa_indices.append(99)

        # Sequence should be unchanged
        assert seq.positions == [0, 1, 2]
        assert len(seq) == 3

    def test_create_numeric(self) -> None:
        """Test create_numeric factory method."""
        seq = EvolvingSequence.create_numeric(5)

        assert len(seq) == 5
        assert seq.positions == [0, 1, 2, 3, 4]
        assert list(seq.aa_indices) == [0, 0, 0, 0, 0]

    def test_create_numeric_zero_length(self) -> None:
        """Test create_numeric with zero length."""
        seq = EvolvingSequence.create_numeric(0)

        assert len(seq) == 0
        assert seq.positions == []
        assert len(seq.aa_indices) == 0

    def test_create_numeric_negative_raises(self) -> None:
        """Test that negative length raises ValueError."""
        with pytest.raises(ValueError, match="non-negative"):
            EvolvingSequence.create_numeric(-1)

    def test_mismatched_lengths_raises(self) -> None:
        """Test that mismatched positions/aa_indices raises ValueError."""
        with pytest.raises(ValueError, match="length"):
            EvolvingSequence(positions=[0, 1, 2], aa_indices=np.array([5, 10]))


class TestEvolvingSequenceLen:
    """Tests for __len__ method."""

    def test_len_empty(self) -> None:
        """Test length of empty sequence."""
        seq = EvolvingSequence()
        assert len(seq) == 0

    def test_len_nonempty(self) -> None:
        """Test length of nonempty sequence."""
        seq = EvolvingSequence.create([0, 1, 2, 3], [1, 2, 3, 4])
        assert len(seq) == 4


class TestEvolvingSequenceCopy:
    """Tests for copy method."""

    def test_copy_creates_independent_instance(self) -> None:
        """Test that copy creates a deep copy."""
        original = EvolvingSequence.create([0, 1, 2], [5, 10, 15])
        copied = original.copy()

        # Modify original
        original.positions.append(99)
        original.set_aa(0, 99)

        # Copy should be unchanged
        assert copied.positions == [0, 1, 2]
        assert copied.get_aa(0) == 5

    def test_copy_preserves_values(self) -> None:
        """Test that copy preserves all values."""
        original = EvolvingSequence.create([10, 20, 30], [1, 2, 3])
        copied = original.copy()

        assert copied.positions == original.positions
        assert list(copied.aa_indices) == list(original.aa_indices)


class TestEvolvingSequenceInsert:
    """Tests for insert method."""

    def test_insert_at_start(self) -> None:
        """Test insertion at position 0."""
        seq = EvolvingSequence.create([0, 1, 2], [5, 10, 15])
        seq.insert(0, [100, 101], np.array([20, 21], dtype=np.int8))

        assert seq.positions == [100, 101, 0, 1, 2]
        assert list(seq.aa_indices) == [20, 21, 5, 10, 15]
        assert len(seq) == 5

    def test_insert_at_end(self) -> None:
        """Test insertion at end of sequence."""
        seq = EvolvingSequence.create([0, 1, 2], [5, 10, 15])
        seq.insert(3, [100, 101], np.array([20, 21], dtype=np.int8))

        assert seq.positions == [0, 1, 2, 100, 101]
        assert list(seq.aa_indices) == [5, 10, 15, 20, 21]
        assert len(seq) == 5

    def test_insert_in_middle(self) -> None:
        """Test insertion in middle of sequence."""
        seq = EvolvingSequence.create([0, 1, 2], [5, 10, 15])
        seq.insert(1, [100], np.array([20], dtype=np.int8))

        assert seq.positions == [0, 100, 1, 2]
        assert list(seq.aa_indices) == [5, 20, 10, 15]
        assert len(seq) == 4

    def test_insert_into_empty(self) -> None:
        """Test insertion into empty sequence."""
        seq = EvolvingSequence()
        seq.insert(0, [100, 101], np.array([20, 21], dtype=np.int8))

        assert seq.positions == [100, 101]
        assert list(seq.aa_indices) == [20, 21]

    def test_insert_empty_list(self) -> None:
        """Test inserting empty list (no-op)."""
        seq = EvolvingSequence.create([0, 1, 2], [5, 10, 15])
        seq.insert(1, [], np.array([], dtype=np.int8))

        assert seq.positions == [0, 1, 2]
        assert len(seq) == 3

    def test_insert_negative_site_raises(self) -> None:
        """Test that negative site raises ValueError."""
        seq = EvolvingSequence.create([0, 1, 2], [5, 10, 15])
        with pytest.raises(ValueError, match="out of bounds"):
            seq.insert(-1, [100], np.array([20], dtype=np.int8))

    def test_insert_beyond_end_raises(self) -> None:
        """Test that site beyond end raises ValueError."""
        seq = EvolvingSequence.create([0, 1, 2], [5, 10, 15])
        with pytest.raises(ValueError, match="out of bounds"):
            seq.insert(4, [100], np.array([20], dtype=np.int8))

    def test_insert_mismatched_lengths_raises(self) -> None:
        """Test that mismatched new_positions/new_aa_indices raises."""
        seq = EvolvingSequence.create([0, 1, 2], [5, 10, 15])
        with pytest.raises(ValueError, match="length"):
            seq.insert(1, [100, 101], np.array([20], dtype=np.int8))


class TestEvolvingSequenceDelete:
    """Tests for delete method."""

    def test_delete_single(self) -> None:
        """Test deletion of single position."""
        seq = EvolvingSequence.create([0, 1, 2, 3], [5, 10, 15, 20])
        seq.delete(1, 1)

        assert seq.positions == [0, 2, 3]
        assert list(seq.aa_indices) == [5, 15, 20]
        assert len(seq) == 3

    def test_delete_range(self) -> None:
        """Test deletion of range."""
        seq = EvolvingSequence.create([0, 1, 2, 3, 4], [5, 10, 15, 20, 25])
        seq.delete(1, 3)

        assert seq.positions == [0, 4]
        assert list(seq.aa_indices) == [5, 25]
        assert len(seq) == 2

    def test_delete_from_start(self) -> None:
        """Test deletion from start."""
        seq = EvolvingSequence.create([0, 1, 2], [5, 10, 15])
        seq.delete(0, 0)

        assert seq.positions == [1, 2]
        assert list(seq.aa_indices) == [10, 15]

    def test_delete_to_end(self) -> None:
        """Test deletion to end."""
        seq = EvolvingSequence.create([0, 1, 2], [5, 10, 15])
        seq.delete(2, 2)

        assert seq.positions == [0, 1]
        assert list(seq.aa_indices) == [5, 10]

    def test_delete_all(self) -> None:
        """Test deletion of entire sequence."""
        seq = EvolvingSequence.create([0, 1, 2], [5, 10, 15])
        seq.delete(0, 2)

        assert seq.positions == []
        assert len(seq.aa_indices) == 0
        assert len(seq) == 0

    def test_delete_negative_start_raises(self) -> None:
        """Test that negative start raises ValueError."""
        seq = EvolvingSequence.create([0, 1, 2], [5, 10, 15])
        with pytest.raises(ValueError, match="Invalid deletion range"):
            seq.delete(-1, 1)

    def test_delete_end_beyond_length_raises(self) -> None:
        """Test that end beyond length raises ValueError."""
        seq = EvolvingSequence.create([0, 1, 2], [5, 10, 15])
        with pytest.raises(ValueError, match="Invalid deletion range"):
            seq.delete(0, 3)

    def test_delete_start_greater_than_end_raises(self) -> None:
        """Test that start > end raises ValueError."""
        seq = EvolvingSequence.create([0, 1, 2], [5, 10, 15])
        with pytest.raises(ValueError, match="Invalid deletion range"):
            seq.delete(2, 1)


class TestEvolvingSequenceGetSet:
    """Tests for get_aa, set_aa, get_position methods."""

    def test_get_aa(self) -> None:
        """Test getting amino acid at site."""
        seq = EvolvingSequence.create([0, 1, 2], [5, 10, 15])

        assert seq.get_aa(0) == 5
        assert seq.get_aa(1) == 10
        assert seq.get_aa(2) == 15

    def test_set_aa(self) -> None:
        """Test setting amino acid at site."""
        seq = EvolvingSequence.create([0, 1, 2], [5, 10, 15])
        seq.set_aa(1, 99)

        assert seq.get_aa(1) == 99
        assert list(seq.aa_indices) == [5, 99, 15]

    def test_get_position(self) -> None:
        """Test getting position ID at site."""
        seq = EvolvingSequence.create([100, 200, 300], [5, 10, 15])

        assert seq.get_position(0) == 100
        assert seq.get_position(1) == 200
        assert seq.get_position(2) == 300


class TestEvolvingSequenceIntegration:
    """Integration tests combining multiple operations."""

    def test_insert_then_delete(self) -> None:
        """Test inserting then deleting."""
        seq = EvolvingSequence.create([0, 1, 2], [5, 10, 15])

        # Insert at position 1
        seq.insert(1, [100, 101], np.array([20, 21], dtype=np.int8))
        assert len(seq) == 5
        assert seq.positions == [0, 100, 101, 1, 2]

        # Delete the inserted positions
        seq.delete(1, 2)
        assert len(seq) == 3
        assert seq.positions == [0, 1, 2]
        assert list(seq.aa_indices) == [5, 10, 15]

    def test_multiple_insertions(self) -> None:
        """Test multiple sequential insertions."""
        seq = EvolvingSequence.create([0], [5])

        seq.insert(1, [10], np.array([10], dtype=np.int8))
        seq.insert(2, [20], np.array([20], dtype=np.int8))
        seq.insert(0, [100], np.array([100], dtype=np.int8))

        assert len(seq) == 4
        assert seq.positions == [100, 0, 10, 20]

    def test_multiple_deletions(self) -> None:
        """Test multiple sequential deletions."""
        seq = EvolvingSequence.create([0, 1, 2, 3, 4], [5, 10, 15, 20, 25])

        seq.delete(4, 4)  # Delete last
        assert seq.positions == [0, 1, 2, 3]

        seq.delete(0, 0)  # Delete first
        assert seq.positions == [1, 2, 3]

        seq.delete(1, 1)  # Delete middle
        assert seq.positions == [1, 3]
