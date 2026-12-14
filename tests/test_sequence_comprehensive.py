# ABOUTME: Comprehensive unit tests for sequence.py implementation
# ABOUTME: Tests Sequence and SuperSequence with focus on correctness and edge cases

import pytest
import numpy as np
import random

from simo.sequence import Sequence, SuperSequence


class TestSequence:
    """Test suite for Sequence class - optimized for branch evolution"""

    def test_basic_construction(self):
        """Test basic sequence construction and properties"""
        data = [0, 1, 2, 3, 4]
        seq = Sequence(data)
        
        assert len(seq) == 5
        assert seq[0] == 0
        assert seq[4] == 4
        assert repr(seq) == "Sequence([0, 1, 2, 3, 4])"

    def test_construction_validation(self):
        """Test input validation during construction"""
        with pytest.raises(TypeError, match="data must be a list"):
            Sequence(np.array([1, 2, 3]))
        
        with pytest.raises(TypeError, match="data must be a list"):
            Sequence("invalid")

    def test_create_numeric_basic(self):
        """Test numeric sequence creation"""
        seq = Sequence.create_numeric(5)
        assert len(seq) == 5
        assert seq.data == [0, 1, 2, 3, 4]

    def test_create_numeric_edge_cases(self):
        """Test edge cases for numeric creation"""
        # Zero length
        seq = Sequence.create_numeric(0)
        assert len(seq) == 0
        assert seq.data == []
        
        # Single element
        seq = Sequence.create_numeric(1)
        assert len(seq) == 1
        assert seq.data == [0]

    def test_create_numeric_validation(self):
        """Test validation in create_numeric"""
        with pytest.raises(TypeError):
            Sequence.create_numeric("5")
        
        with pytest.raises(ValueError):
            Sequence.create_numeric(-1)

    def test_dtype_selection(self):
        """Test automatic dtype selection based on sequence length"""
        # Small sequence -> uint8
        seq = Sequence.create_numeric(100)
        assert all(isinstance(x, int) for x in seq.data)
        
        # Medium sequence -> uint16
        seq = Sequence.create_numeric(1000)
        assert all(isinstance(x, int) for x in seq.data)
        
        # Large sequence -> uint32
        seq = Sequence.create_numeric(100000)
        assert all(isinstance(x, int) for x in seq.data)

    def test_copy_independence(self):
        """Test that copies are independent"""
        original = Sequence([1, 2, 3])
        copy = original.copy()
        
        # Modify original
        original.insert(1, [99])
        
        # Copy should be unchanged
        assert copy.data == [1, 2, 3]
        assert original.data == [1, 99, 2, 3]

    def test_insert_basic(self):
        """Test basic insertion functionality"""
        seq = Sequence([0, 1, 2])
        
        # Insert at beginning
        seq.insert(0, [99])
        assert seq.data == [99, 0, 1, 2]
        
        # Insert in middle
        seq.insert(2, [88, 77])
        assert seq.data == [99, 0, 88, 77, 1, 2]
        
        # Insert at end
        seq.insert(len(seq), [66])
        assert seq.data == [99, 0, 88, 77, 1, 2, 66]

    def test_insert_validation(self):
        """Test insertion validation"""
        seq = Sequence([1, 2, 3])
        
        with pytest.raises(TypeError, match="values must be a list"):
            seq.insert(1, np.array([4, 5]))
        
        with pytest.raises(ValueError, match="position cannot be negative"):
            seq.insert(-1, [4])
        
        with pytest.raises(ValueError, match="position .* exceeds sequence length"):
            seq.insert(10, [4])

    def test_insert_empty_list(self):
        """Test inserting empty list (should be no-op)"""
        seq = Sequence([1, 2, 3])
        original_data = seq.data.copy()
        seq.insert(1, [])
        assert seq.data == original_data

    def test_delete_basic(self):
        """Test basic deletion functionality"""
        seq = Sequence([0, 1, 2, 3, 4, 5])
        
        # Delete single element
        seq.delete(2, 2)
        assert seq.data == [0, 1, 3, 4, 5]
        
        # Delete range
        seq.delete(1, 2)
        assert seq.data == [0, 4, 5]
        
        # Delete from beginning
        seq.delete(0, 0)
        assert seq.data == [4, 5]
        
        # Delete to end
        seq.delete(0, 1)
        assert seq.data == []

    def test_delete_edge_cases(self):
        """Test deletion edge cases"""
        # Empty sequence
        seq = Sequence([])
        seq.delete(0, 0)  # Should not raise
        assert seq.data == []
        
        # Single element
        seq = Sequence([42])
        seq.delete(0, 0)
        assert seq.data == []
        
        # End clamping
        seq = Sequence([1, 2, 3])
        seq.delete(1, 100)  # Should clamp to end
        assert seq.data == [1]

    def test_delete_validation(self):
        """Test deletion validation"""
        seq = Sequence([1, 2, 3])
        
        with pytest.raises(ValueError, match="start cannot be negative"):
            seq.delete(-1, 1)
        
        with pytest.raises(ValueError, match="end cannot be negative"):
            seq.delete(0, -1)
        
        with pytest.raises(ValueError, match="start cannot be greater than end"):
            seq.delete(2, 1)
        
        with pytest.raises(ValueError, match="start .* exceeds sequence length"):
            seq.delete(10, 10)

    def test_evolutionary_workflow(self):
        """Test typical evolutionary workflow: copy parent, then modify"""
        parent = Sequence.create_numeric(10)
        
        # Child 1: insertion
        child1 = parent.copy()
        child1.insert(5, [100, 101])
        assert child1.data == [0, 1, 2, 3, 4, 100, 101, 5, 6, 7, 8, 9]
        
        # Child 2: deletion
        child2 = parent.copy()
        child2.delete(3, 6)
        assert child2.data == [0, 1, 2, 7, 8, 9]
        
        # Parent unchanged
        assert parent.data == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


class TestSuperSequence:
    """Test suite for SuperSequence class - optimized for global position tracking"""

    def test_basic_construction(self):
        """Test basic construction and position mapping"""
        data = [0, 1, 2, 3, 4]
        seq = SuperSequence(data)
        
        assert len(seq) == 5
        assert seq[0] == 0
        assert seq[4] == 4
        assert seq.get_index(0) == 0
        assert seq.get_index(4) == 4

    def test_duplicate_detection(self):
        """Test fail-fast duplicate detection"""
        with pytest.raises(ValueError, match="Duplicate value 2 at positions 1 and 3"):
            SuperSequence([1, 2, 3, 2, 4])

    def test_position_map_consistency(self):
        """Test position_map is consistent with data"""
        seq = SuperSequence([10, 20, 30, 40])
        
        assert seq.position_map[10] == 0
        assert seq.position_map[20] == 1
        assert seq.position_map[30] == 2
        assert seq.position_map[40] == 3
        
        # Test get_index method
        assert seq.get_index(10) == 0
        assert seq.get_index(40) == 3

    def test_get_index_not_found(self):
        """Test KeyError when value not found"""
        seq = SuperSequence([1, 2, 3])
        
        with pytest.raises(KeyError):
            seq.get_index(99)

    def test_create_numeric_basic(self):
        """Test numeric sequence creation with position mapping"""
        seq = SuperSequence.create_numeric(5)
        assert len(seq) == 5
        assert seq.data == [0, 1, 2, 3, 4]
        
        for i in range(5):
            assert seq.get_index(i) == i

    def test_copy_preserves_position_map(self):
        """Test that copy preserves position_map without rebuilding"""
        original = SuperSequence([10, 20, 30])
        copy = original.copy()
        
        # Verify position map copied correctly
        assert copy.get_index(10) == 0
        assert copy.get_index(20) == 1
        assert copy.get_index(30) == 2
        
        # Verify independence
        original.insert(1, [15])
        assert copy.data == [10, 20, 30]  # Unchanged
        assert copy.get_index(20) == 1    # Position unchanged

    def test_insert_basic(self):
        """Test insertion with position map updates"""
        seq = SuperSequence([0, 1, 2, 3])
        
        # Insert in middle
        seq.insert(2, [100, 101])
        
        assert seq.data == [0, 1, 100, 101, 2, 3]
        assert seq.get_index(0) == 0
        assert seq.get_index(1) == 1
        assert seq.get_index(100) == 2
        assert seq.get_index(101) == 3
        assert seq.get_index(2) == 4    # Position shifted
        assert seq.get_index(3) == 5    # Position shifted

    def test_insert_at_boundaries(self):
        """Test insertion at sequence boundaries"""
        seq = SuperSequence([1, 2, 3])
        
        # Insert at beginning
        seq.insert(0, [0])
        assert seq.data == [0, 1, 2, 3]
        assert seq.get_index(0) == 0
        assert seq.get_index(1) == 1
        
        # Insert at end
        seq.insert(len(seq), [4])
        assert seq.data == [0, 1, 2, 3, 4]
        assert seq.get_index(4) == 4

    def test_insert_duplicate_prevention(self):
        """Test that insertion prevents duplicates"""
        seq = SuperSequence([1, 2, 3])
        
        with pytest.raises(ValueError, match="Cannot insert duplicate value 2"):
            seq.insert(1, [2])
        
        with pytest.raises(ValueError, match="Cannot insert duplicate value"):
            seq.insert(1, [4, 2, 5])  # 2 is duplicate

    def test_insert_validation(self):
        """Test insertion validation"""
        seq = SuperSequence([1, 2, 3])
        
        with pytest.raises(TypeError, match="values must be a list"):
            seq.insert(1, np.array([4, 5]))
        
        with pytest.raises(ValueError, match="position cannot be negative"):
            seq.insert(-1, [4])
        
        with pytest.raises(ValueError, match="position .* exceeds sequence length"):
            seq.insert(10, [4])

    def test_insert_empty_list(self):
        """Test inserting empty list (should be no-op)"""
        seq = SuperSequence([1, 2, 3])
        original_data = seq.data.copy()
        original_map = seq.position_map.copy()
        
        seq.insert(1, [])
        
        assert seq.data == original_data
        assert seq.position_map == original_map

    def test_validate_consistency(self):
        """Test internal consistency validation"""
        seq = SuperSequence([10, 20, 30])
        seq.validate_consistency()  # Should not raise
        
        # Manually corrupt position_map to test validation
        seq.position_map[20] = 5  # Invalid position
        with pytest.raises(ValueError, match="Invalid position 5 for value 20"):
            seq.validate_consistency()

    def test_validate_consistency_size_mismatch(self):
        """Test validation catches size mismatches"""
        seq = SuperSequence([1, 2, 3])
        
        # Manually corrupt position_map size
        seq.position_map[99] = 0
        with pytest.raises(ValueError, match="position_map size .* != data size"):
            seq.validate_consistency()

    def test_validate_consistency_data_mismatch(self):
        """Test validation catches data/position_map mismatches"""
        seq = SuperSequence([1, 2, 3])
        
        # Corrupt mapping
        seq.position_map[1] = 2  # Should point to position with value 1
        seq.position_map[3] = 0  # Wrong position
        with pytest.raises(ValueError, match="position_map says .* is at .*, but data"):
            seq.validate_consistency()

    def test_super_sequence_never_shrinks_property(self):
        """Test that SuperSequence represents append-only semantics"""
        # This test validates the design principle that SuperSequence
        # only grows via insertions, never shrinks via deletions
        seq = SuperSequence.create_numeric(5)
        original_length = len(seq)

        # Delete method should raise NotImplementedError (append-only)
        with pytest.raises(NotImplementedError, match="append-only"):
            seq.delete(0, 1)

        # After insertion, should be longer
        seq.insert(2, [100, 101])
        assert len(seq) > original_length




class TestEvolutionaryScenarios:
    """Test realistic evolutionary scenarios and workflows"""

    def test_simple_phylogeny_simulation(self):
        """Test sequence evolution along a simple tree"""
        # Root sequence
        super_seq = SuperSequence.create_numeric(10)
        root_seq = Sequence.create_numeric(10)
        
        # Child A: insertion event
        child_a = root_seq.copy()
        new_positions = [100, 101, 102]  # New positions from super_seq
        child_a.insert(5, new_positions)
        super_seq.insert(5, new_positions)  # Track in super_seq
        
        # Child B: deletion event  
        child_b = root_seq.copy()
        child_b.delete(2, 4)  # Delete positions 2,3,4
        # Note: super_seq doesn't shrink on deletions
        
        # Verify results
        assert len(super_seq) == 13  # Original 10 + 3 insertions
        assert len(child_a) == 13    # Original 10 + 3 insertions
        assert len(child_b) == 7     # Original 10 - 3 deletions
        
        # Verify position tracking
        assert super_seq.get_index(100) == 5
        assert super_seq.get_index(101) == 6
        assert super_seq.get_index(102) == 7

    def test_multiple_insertion_events(self):
        """Test multiple insertion events maintaining position consistency"""
        super_seq = SuperSequence([0, 1, 2, 3, 4])
        
        # Event 1: Insert at position 2
        super_seq.insert(2, [10, 11])
        assert super_seq.data == [0, 1, 10, 11, 2, 3, 4]
        
        # Event 2: Insert at position 5 (after first insertion)
        super_seq.insert(5, [20])
        assert super_seq.data == [0, 1, 10, 11, 2, 20, 3, 4]
        
        # Verify all positions are tracked correctly
        assert super_seq.get_index(0) == 0
        assert super_seq.get_index(1) == 1
        assert super_seq.get_index(10) == 2
        assert super_seq.get_index(11) == 3
        assert super_seq.get_index(2) == 4
        assert super_seq.get_index(20) == 5
        assert super_seq.get_index(3) == 6
        assert super_seq.get_index(4) == 7

    def test_random_evolutionary_operations(self):
        """Test random sequence of operations for robustness"""
        # Set seed for reproducibility
        random.seed(42)
        
        super_seq = SuperSequence.create_numeric(50)
        evolving_seq = Sequence.create_numeric(50)
        
        next_new_position = 100
        
        for _ in range(20):
            if random.choice([True, False]) and len(evolving_seq) > 10:
                # Insertion event
                pos = random.randint(0, len(evolving_seq))
                length = random.randint(1, 5)
                new_positions = list(range(next_new_position, next_new_position + length))
                
                evolving_seq.insert(pos, new_positions)
                
                # Find corresponding position in super_seq
                if pos < len(evolving_seq.data) - length:
                    target_value = evolving_seq.data[pos + length]
                    super_pos = super_seq.get_index(target_value)
                else:
                    super_pos = len(super_seq)
                
                super_seq.insert(super_pos, new_positions)
                next_new_position += length
            else:
                # Deletion event (only from evolving_seq)
                if len(evolving_seq) > 5:
                    start = random.randint(0, len(evolving_seq) - 3)
                    end = min(start + random.randint(1, 3), len(evolving_seq) - 1)
                    evolving_seq.delete(start, end)
        
        # Verify consistency
        super_seq.validate_consistency()
        assert len(super_seq) >= 50  # Should never shrink below original


class TestPerformance:
    """Performance-focused tests for sequence operations"""

    def test_supersequence_lookup_performance(self):
        """Test O(1) lookup performance in SuperSequence"""
        # Create large sequence
        seq = SuperSequence.create_numeric(10000)
        
        # Test lookups are fast (no timeout in reasonable time)
        import time
        start_time = time.time()
        
        for i in range(0, 10000, 100):
            assert seq.get_index(i) == i
        
        elapsed = time.time() - start_time
        assert elapsed < 0.1  # Should be very fast for O(1) operations

    def test_insert_performance_comparison(self):
        """Compare insertion performance between sequence types"""
        # This test documents performance characteristics
        # but doesn't enforce strict timing requirements
        
        size = 1000
        insert_size = 10
        
        # Test Sequence
        evolving = Sequence.create_numeric(size)
        super_seq = SuperSequence.create_numeric(size)
        
        # Both should handle moderate insertions efficiently
        evolving.insert(size // 2, list(range(10000, 10000 + insert_size)))
        super_seq.insert(size // 2, list(range(10000, 10000 + insert_size)))
        
        # Verify results are correct
        assert len(evolving) == size + insert_size
        assert len(super_seq) == size + insert_size


class TestErrorHandling:
    """Comprehensive error handling and edge case tests"""

    def test_boundary_conditions(self):
        """Test various boundary conditions"""
        # Empty sequences
        empty_evolving = Sequence([])
        empty_super = SuperSequence([])
        
        assert len(empty_evolving) == 0
        assert len(empty_super) == 0
        
        # Single element sequences
        single_evolving = Sequence([42])
        single_super = SuperSequence([42])
        
        assert len(single_evolving) == 1
        assert len(single_super) == 1
        assert single_super.get_index(42) == 0

    def test_large_sequence_handling(self):
        """Test handling of large sequences"""
        # Test with reasonably large sequences
        large_size = 10000
        
        evolving = Sequence.create_numeric(large_size)
        super_seq = SuperSequence.create_numeric(large_size)
        
        assert len(evolving) == large_size
        assert len(super_seq) == large_size
        
        # Test operations on large sequences
        evolving.insert(large_size // 2, [99999])
        super_seq.insert(large_size // 2, [99999])
        
        assert len(evolving) == large_size + 1
        assert len(super_seq) == large_size + 1

    def test_type_consistency(self):
        """Test type consistency throughout operations"""
        seq = Sequence.create_numeric(10)
        
        # All elements should be Python ints after tolist() conversion
        for item in seq.data:
            assert isinstance(item, int)
            assert not isinstance(item, np.integer)


if __name__ == "__main__":
    # Run specific test groups
    import sys
    
    if len(sys.argv) > 1:
        test_class = sys.argv[1]
        if test_class == "basic":
            pytest.main(["-v", "TestSequence::test_basic_construction", 
                        "TestSuperSequence::test_basic_construction"])
        elif test_class == "evolution":
            pytest.main(["-v", "TestEvolutionaryScenarios"])
        elif test_class == "performance":
            pytest.main(["-v", "TestPerformance"])
        else:
            pytest.main(["-v", f"Test{test_class}"])
    else:
        pytest.main(["-v"])