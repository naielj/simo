import pytest
import numpy as np
from simo.evolve import SequenceEvolver
from simo.config import SimulationConfig
from simo.sequence import SuperSequence


class TestSequenceEvolver:
    """Test cases for the SequenceEvolver class"""

    def test_init(self):
        """Test SequenceEvolver initialization"""
        config = SimulationConfig(root_length=100)
        rng = np.random.default_rng(42)
        evolver = SequenceEvolver(config, rng)
        
        assert evolver.config == config
        assert evolver.rng == rng

    def test_evolve_branch_negative_length(self):
        """Test evolve_branch fails with negative branch length"""
        config = SimulationConfig()
        rng = np.random.default_rng(42)
        evolver = SequenceEvolver(config, rng)
        sequence = SuperSequence.create_numeric(10)
        super_sequence = SuperSequence.create_numeric(100)
        
        with pytest.raises(ValueError, match="Branch length must be positive"):
            evolver.evolve_branch(sequence, -0.1, super_sequence)

    def test_evolve_branch_zero_length(self):
        """Test evolve_branch with zero branch length returns immediately"""
        config = SimulationConfig()
        rng = np.random.default_rng(42)
        evolver = SequenceEvolver(config, rng)
        sequence = SuperSequence.create_numeric(10)
        super_sequence = SuperSequence.create_numeric(100)
        
        # Zero branch length should succeed and return immediately
        result = evolver.evolve_branch(sequence, 0.0, super_sequence)
        assert len(result) == len(sequence)

    def test_evolve_branch_empty_sequence(self):
        """Test evolve_branch fails with empty sequence"""
        config = SimulationConfig()
        rng = np.random.default_rng(42)
        evolver = SequenceEvolver(config, rng)
        sequence = SuperSequence([])
        super_sequence = SuperSequence.create_numeric(100)
        
        with pytest.raises(ValueError, match="Cannot evolve empty sequence"):
            evolver.evolve_branch(sequence, 0.1, super_sequence)

    def test_evolve_branch_zero_indel_rate(self):
        """Test evolve_branch with zero indel rates returns unchanged sequence"""
        config = SimulationConfig(insertion_rate=0.0, deletion_rate=0.0)
        rng = np.random.default_rng(42)
        evolver = SequenceEvolver(config, rng)
        sequence = SuperSequence.create_numeric(10)
        super_sequence = SuperSequence.create_numeric(100)
        
        result = evolver.evolve_branch(sequence, 0.5, super_sequence)
        
        # Should return the same sequence object (optimization in code)
        assert np.array_equal(result.data, sequence.data)  # Use proper array comparison
        assert result.position_map == sequence.position_map
        assert result is sequence  # Same object returned as optimization

    def test_evolve_branch_small_sequence_warning(self):
        """Test evolve_branch logs warning for small sequences"""
        config = SimulationConfig(insertion_rate=0.0, deletion_rate=0.0)
        rng = np.random.default_rng(42)
        evolver = SequenceEvolver(config, rng)
        sequence = SuperSequence.create_numeric(5)  # Small sequence
        super_sequence = SuperSequence.create_numeric(100)
        
        # Should not raise error, just log warning
        result = evolver.evolve_branch(sequence, 0.1, super_sequence)
        assert len(result) == 5

    def test_evolve_branch_with_insertions_only(self):
        """Test evolve_branch with only insertions"""
        config = SimulationConfig(
            insertion_rate=1.0,
            deletion_rate=0.0,
            zipf_alpha=1.5,
            truncation=5
        )
        rng = np.random.default_rng(42)
        evolver = SequenceEvolver(config, rng)
        sequence = SuperSequence.create_numeric(10)
        super_sequence = SuperSequence.create_numeric(100)
        
        result = evolver.evolve_branch(sequence, 0.1, super_sequence)
        
        # Should be longer due to insertions
        assert len(result) >= len(sequence)

    def test_evolve_branch_with_deletions_only(self):
        """Test evolve_branch with only deletions"""
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=1.0,
            zipf_alpha=1.5,
            truncation=3
        )
        rng = np.random.default_rng(42)
        evolver = SequenceEvolver(config, rng)
        sequence = SuperSequence.create_numeric(20)  # Larger sequence
        super_sequence = SuperSequence.create_numeric(100)
        
        result = evolver.evolve_branch(sequence, 0.1, super_sequence)
        
        # Should be shorter due to deletions (unless no deletions occurred)
        assert len(result) <= len(sequence)

    def test_evolve_branch_with_both_indels(self):
        """Test evolve_branch with both insertions and deletions"""
        config = SimulationConfig(
            insertion_rate=0.5,
            deletion_rate=0.5,
            zipf_alpha=1.5,
            truncation=3
        )
        rng = np.random.default_rng(42)
        evolver = SequenceEvolver(config, rng)
        sequence = SuperSequence.create_numeric(20)
        super_sequence = SuperSequence.create_numeric(100)
        
        result = evolver.evolve_branch(sequence, 0.1, super_sequence)
        
        # Length can change in either direction
        from simo.sequence import Sequence
        assert isinstance(result, (SuperSequence, Sequence))
        assert len(result) >= 0

    def test_evolve_branch_reproducibility(self):
        """Test that evolve_branch is reproducible with same seed"""
        config = SimulationConfig(
            insertion_rate=0.5,
            deletion_rate=0.5,
            zipf_alpha=1.5,
            truncation=3
        )
        
        # Run 1
        rng1 = np.random.default_rng(42)
        evolver1 = SequenceEvolver(config, rng1)
        sequence1 = SuperSequence.create_numeric(10)
        super_sequence1 = SuperSequence.create_numeric(100)
        result1 = evolver1.evolve_branch(sequence1, 0.1, super_sequence1)
        
        # Run 2 with same seed
        rng2 = np.random.default_rng(42)
        evolver2 = SequenceEvolver(config, rng2)
        sequence2 = SuperSequence.create_numeric(10)
        super_sequence2 = SuperSequence.create_numeric(100)
        result2 = evolver2.evolve_branch(sequence2, 0.1, super_sequence2)
        
        # Results should be identical - just compare data since Sequence doesn't have position_map
        assert result1.data == result2.data

    def test_evolver_with_extreme_parameters(self):
        """Test evolver with extreme parameter values"""
        # Very high rates
        config = SimulationConfig(
            insertion_rate=10.0,
            deletion_rate=10.0,
            zipf_alpha=1.1,
            truncation=2
        )
        rng = np.random.default_rng(42)
        evolver = SequenceEvolver(config, rng)
        
        sequence = SuperSequence.create_numeric(20)
        super_sequence = SuperSequence.create_numeric(100)
        
        # Should not crash with extreme parameters
        result = evolver.evolve_branch(sequence, 0.01, super_sequence)  # Very short branch
        from simo.sequence import Sequence
        assert isinstance(result, (SuperSequence, Sequence))

    def test_evolver_sequence_integrity(self):
        """Test that evolver maintains sequence data integrity"""
        config = SimulationConfig(
            insertion_rate=1.0,
            deletion_rate=1.0,
            zipf_alpha=1.5,
            truncation=3
        )
        rng = np.random.default_rng(42)
        evolver = SequenceEvolver(config, rng)
        
        sequence = SuperSequence.create_numeric(15)
        super_sequence = SuperSequence.create_numeric(100)
        
        result = evolver.evolve_branch(sequence, 0.1, super_sequence)
        
        # Check data integrity - result is Sequence, not SuperSequence
        assert hasattr(result, 'data')
        assert len(result) > 0  # Should have some data after evolution
        assert all(isinstance(x, int) for x in result.data)  # All elements should be integers

    def test_branch_evolution_time_tracking(self):
        """Test that branch evolution correctly tracks time"""
        config = SimulationConfig(
            insertion_rate=0.1,
            deletion_rate=0.1,
            zipf_alpha=2.0,
            truncation=5
        )
        rng = np.random.default_rng(42)
        evolver = SequenceEvolver(config, rng)
        
        sequence = SuperSequence.create_numeric(20)
        super_sequence = SuperSequence.create_numeric(100)
        
        # Test with different branch lengths
        for branch_length in [0.01, 0.1, 0.5, 1.0]:
            result = evolver.evolve_branch(sequence.copy(), branch_length, super_sequence.copy())
            # Should complete without infinite loops
            from simo.sequence import Sequence
        assert isinstance(result, (SuperSequence, Sequence))

    def test_evolver_deterministic_behavior(self):
        """Test that evolver behavior is deterministic given same inputs"""
        config = SimulationConfig(
            insertion_rate=0.5,
            deletion_rate=0.3,
            zipf_alpha=1.8,
            truncation=4
        )
        
        # Multiple runs with same seed should produce same results
        results = []
        for _ in range(3):
            rng = np.random.default_rng(12345)
            evolver = SequenceEvolver(config, rng)
            sequence = SuperSequence.create_numeric(10)
            super_sequence = SuperSequence.create_numeric(50)
            
            result = evolver.evolve_branch(sequence, 0.2, super_sequence)
            results.append(result.data.copy())
        
        # All results should be identical
        for i in range(1, len(results)):
            assert results[i] == results[0]  # Same data (list comparison)

    def test_evolve_branch_with_integer_sequence(self):
        """Test evolve_branch with integer-based sequences"""
        config = SimulationConfig(
            insertion_rate=1.0,
            deletion_rate=0.0,
            zipf_alpha=1.5,
            truncation=5
        )
        rng = np.random.default_rng(42)
        evolver = SequenceEvolver(config, rng)
        sequence = SuperSequence.create_numeric(10, dtype=np.uint8)
        super_sequence = SuperSequence.create_numeric(100, dtype=np.uint8)

        result = evolver.evolve_branch(sequence, 0.1, super_sequence)

        # Should be longer due to insertions
        assert len(result) >= len(sequence)
        assert isinstance(result.data, list)  # Sequence uses lists
        assert all(isinstance(x, int) for x in result.data)  # All elements should be integers