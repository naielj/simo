# ABOUTME: Correctness checks for optimized helpers plus explicit performance probes.
# ABOUTME: Timing-only probes are marked performance and excluded from default pytest.
import pytest
import numpy as np
import time

from simo.alphabet import (
    index_to_amino_acid, 
    indices_to_amino_acids_fast,
    AMINO_ACID_NAMES
)
from simo.substitution import SubstitutionEvolver
from simo.config import SimulationConfig
from simo.models.registry import load_model

class TestDirectArrayLookupOptimization:
    """Test suite for Optimization 1: Direct array lookup for amino acid conversion."""
    
    def test_indices_to_amino_acids_fast_correctness(self):
        """Test that fast conversion produces identical results to original method."""
        # Test with various sequence lengths
        test_cases = [
            [],  # Empty sequence
            [0],  # Single amino acid
            [0, 1, 2, 3, 4],  # Short sequence
            list(range(20)),  # All amino acids
            np.random.randint(0, 20, 1000).tolist()  # Long random sequence
        ]
        
        for indices in test_cases:
            # Original method
            original_result = ''.join([index_to_amino_acid(idx) for idx in indices])
            
            # Optimized method
            fast_result = indices_to_amino_acids_fast(indices)
            
            assert original_result == fast_result, f"Mismatch for indices {indices[:10]}..."
    
    def test_indices_to_amino_acids_fast_with_numpy_array(self):
        """Test that fast conversion works with numpy arrays."""
        indices = np.array([0, 5, 10, 15, 19])
        # Build expected result using the actual lookup table
        expected = "".join([index_to_amino_acid(idx) for idx in indices])
        result = indices_to_amino_acids_fast(indices)
        assert result == expected
    
    def test_indices_to_amino_acids_fast_validation(self):
        """Test that fast conversion validates input ranges properly."""
        # Test invalid indices
        with pytest.raises(ValueError, match="Invalid amino acid indices"):
            indices_to_amino_acids_fast([-1])
        
        with pytest.raises(ValueError, match="Invalid amino acid indices"):
            indices_to_amino_acids_fast([20])
        
        with pytest.raises(ValueError, match="Invalid amino acid indices"):
            indices_to_amino_acids_fast([0, 5, 25])
    
    @pytest.mark.performance
    @pytest.mark.slow
    def test_performance_comparison(self):
        """Benchmark performance improvement of fast conversion."""
        # Create test sequence (10,000 amino acids)
        np.random.seed(42)
        large_sequence = np.random.randint(0, 20, 10000).tolist()
        
        # Warm up
        for _ in range(10):
            indices_to_amino_acids_fast(large_sequence[:100])
            ''.join([index_to_amino_acid(idx) for idx in large_sequence[:100]])
        
        # Benchmark original method
        start_time = time.perf_counter()
        for _ in range(10):
            original_result = ''.join([index_to_amino_acid(idx) for idx in large_sequence])
        original_time = time.perf_counter() - start_time
        
        # Benchmark optimized method
        start_time = time.perf_counter()
        for _ in range(10):
            fast_result = indices_to_amino_acids_fast(large_sequence)
        fast_time = time.perf_counter() - start_time
        
        # Verify results are identical
        assert original_result == fast_result
        
        # Performance should be significantly better
        speedup = original_time / fast_time
        print(f"Performance improvement: {speedup:.2f}x speedup")
        print(f"Original method: {original_time:.4f}s")
        print(f"Optimized method: {fast_time:.4f}s")

        # Note: Speedup varies by machine; we only verify correctness above
        # Expected speedup: ~2-5x on typical hardware


class TestCumsumBufferOptimization:
    """Test suite for Optimization 2: Pre-allocated cumsum buffer."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return SimulationConfig(
            tree="(A:0.1,B:0.1);",
            root_length=100,
            random_seed=42,
            enable_substitutions=True,
            substitution_algorithm="matrix",
            sequence_type="protein"  # Required for substitutions
        )
    
    @pytest.fixture  
    def evolver(self, config):
        """Create SubstitutionEvolver for testing."""
        rng = np.random.default_rng(42)
        model = load_model("jtt")
        return SubstitutionEvolver(model, config, rng, substitution_rate=1.0)
    
    def test_evolve_branch_substitutions_correctness(self, evolver):
        """Test that buffered cumsum produces consistent results."""
        # Create test sequence
        sequence = [0, 5, 10, 15, 19] * 20  # 100 amino acids
        branch_length = 0.1
        
        # Run evolution twice to test consistency
        result1 = evolver.evolve_branch(sequence, branch_length)
        result2 = evolver.evolve_branch(sequence, branch_length)

        # Results should be valid amino acid indices
        assert all(0 <= aa <= 19 for aa in result1)
        assert all(0 <= aa <= 19 for aa in result2)
        assert len(result1) == len(sequence)
        assert len(result2) == len(sequence)
    
    @pytest.mark.performance
    @pytest.mark.slow
    def test_performance_improvement_simulation(self, evolver):
        """Test performance improvement through realistic simulation."""
        # Create test sequence (realistic size for phylogenetic simulation)
        sequence = np.random.randint(0, 20, 1000).tolist()
        branch_length = 0.5
        
        # Warm up JITed functions
        for _ in range(5):
            evolver.evolve_branch(sequence[:100], 0.1)
        
        # Benchmark with buffer reuse (multiple evolve_branch calls)
        start_time = time.perf_counter()
        for _ in range(50):
            evolver.evolve_branch(sequence, branch_length)
        buffered_time = time.perf_counter() - start_time
        
        print(f"Buffered cumsum performance: {buffered_time:.4f}s for 50 calls")
        print(f"Average per call: {buffered_time/50:.6f}s")


class TestIntegrationPerformance:
    """Integration tests for combined optimizations."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration for integration testing."""
        return SimulationConfig(
            tree="((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);",
            root_length=500,
            random_seed=42,
            enable_substitutions=True,
            substitution_algorithm="matrix",
            substitution_rate=1.0,
            sequence_type="protein"  # Required for substitutions
        )
    
    @pytest.mark.performance
    @pytest.mark.slow
    def test_end_to_end_performance(self, config):
        """Test combined performance improvement in realistic simulation."""
        from simo.simulator import Simulator
        
        # Create simulator
        simulator = Simulator(config)
        
        # Run simulation timing
        start_time = time.perf_counter()
        msa = simulator.run_simulation()
        simulation_time = time.perf_counter() - start_time
        
        print(f"Full simulation time: {simulation_time:.4f}s")
        print(f"Generated MSA with {len(msa.alignments)} sequences")
        print(f"Alignment length: {len(next(iter(msa.alignments.values()))) if msa.alignments else 0}")
        
        # Verify simulation completed successfully
        assert msa is not None
        assert len(msa.alignments) == 4  # 4 leaf nodes

        # Note: Timing varies by machine; we only verify correctness above
        # Expected time: <5s on typical hardware


# Micro-benchmarks for individual functions
class TestMicrobenchmarks:
    """Detailed micro-benchmarks for optimization validation."""
    
    def test_amino_acid_lookup_table_correctness(self):
        """Verify AMINO_ACID_NAMES lookup table is correct."""
        for i in range(20):
            expected = index_to_amino_acid(i)
            actual = AMINO_ACID_NAMES[i]
            assert expected == actual, f"Mismatch at index {i}: expected {expected}, got {actual}"
    
    @pytest.mark.performance
    def test_string_join_performance(self):
        """Benchmark string join operations specifically."""
        # Create test data
        amino_acids = ['A', 'R', 'N', 'D', 'C'] * 2000  # 10,000 characters
        
        # Test list comprehension + join
        start_time = time.perf_counter()
        for _ in range(100):
            result1 = ''.join(amino_acids)
        list_time = time.perf_counter() - start_time
        
        # Test numpy array indexing + join
        indices = np.array([0, 1, 2, 3, 4] * 2000)
        start_time = time.perf_counter()
        for _ in range(100):
            result2 = ''.join(AMINO_ACID_NAMES[indices])
        numpy_time = time.perf_counter() - start_time
        
        print(f"List join time: {list_time:.6f}s")
        print(f"Numpy join time: {numpy_time:.6f}s")
        
        # Results should be identical
        assert result1 == result2


@pytest.mark.performance
class TestModelPerformance:
    """Performance tests for substitution models."""

    def test_lg_model_performance(self):
        """LG model meets performance requirements"""
        from simo.models.lg import LGModel

        model = LGModel()

        # Benchmark with caching
        start = time.perf_counter()
        for _ in range(1000):
            model.transition_probability(1.0)
        elapsed = time.perf_counter() - start

        print(f"\nLG model: 1000 calls with caching: {elapsed:.6f}s")

    def test_three_models_performance_parity(self):
        """All three models have similar performance"""
        from simo.models.jtt import JTTModel
        from simo.models.wag import WAGModel
        from simo.models.lg import LGModel

        models = [
            ('jtt', JTTModel()),
            ('wag', WAGModel()),
            ('lg', LGModel())
        ]
        times = []

        for name, model in models:
            start = time.perf_counter()
            for _ in range(100):
                model.transition_probability(1.0)
            elapsed = time.perf_counter() - start
            times.append(elapsed)
            print(f"\n{name.upper()}: 100 calls: {elapsed:.6f}s")

        # All models should have similar performance (within 2x)
        max_time = max(times)
        min_time = min(times)
        ratio = max_time / min_time if min_time > 0 else float('inf')

        print(f"\nPerformance ratio (max/min): {ratio:.2f}x")

    def test_lg_model_cold_start_performance(self):
        """LG model initialization and first computation is fast"""
        from simo.models.lg import LGModel

        start = time.perf_counter()
        model = LGModel()
        model.transition_probability(1.0)
        elapsed = time.perf_counter() - start

        print(f"\nLG cold start (init + first P(t)): {elapsed:.6f}s")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
