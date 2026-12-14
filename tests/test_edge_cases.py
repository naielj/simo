from simo.simulator import Simulator
from simo.config import SimulationConfig

def test_empty_root_sequence():
    """Test handling of very small root sequences"""
    config = SimulationConfig(
        tree="(A:0.01,B:0.01);",
        root_length=1,  # Minimal sequence
        insertion_rate=0.0,
        deletion_rate=0.0,
        sequence_type='string',
        random_seed=42
    )

    simulator = Simulator(config)
    msa = simulator.run_simulation()

    fasta = msa.to_fasta()
    lines = fasta.strip().split('\n')
    # Should produce valid FASTA with two sequences
    headers = [l for l in lines if l.startswith('>')]
    assert '>A' in headers
    assert '>B' in headers
    # Sequence lines should contain only valid characters
    seq_lines = [l for l in lines if not l.startswith('>')]
    for seq in seq_lines:
        assert set(seq) <= {'X', '-'}

def test_high_indel_rates():
    """Test simulation with very high indel rates"""
    config = SimulationConfig(
        tree="(A:0.1,B:0.1);",
        root_length=10,
        insertion_rate=5.0,  # Very high
        deletion_rate=5.0,   # Very high
        sequence_type='string',
        random_seed=42
    )

    simulator = Simulator(config)
    msa = simulator.run_simulation()

    # Should still produce valid FASTA output
    fasta = msa.to_fasta()
    lines = fasta.strip().split('\n')
    headers = [l for l in lines if l.startswith('>')]
    assert '>A' in headers
    assert '>B' in headers

def test_no_evolution():
    """Test simulation with zero branch lengths"""
    config = SimulationConfig(
        tree="(A:0.0,B:0.0);",  # Zero branch lengths
        root_length=5,
        insertion_rate=1.0,
        deletion_rate=1.0,
        sequence_type='string',
        random_seed=42
    )

    simulator = Simulator(config)
    msa = simulator.run_simulation()

    # Sequences should be identical to root (no evolution occurred)
    fasta = msa.to_fasta()
    lines = fasta.strip().split('\n')
    seq_lines = [l for l in lines if not l.startswith('>')]
    # Both sequences should be identical and contain no gaps
    assert len(set(seq_lines)) == 1
    assert '-' not in seq_lines[0]
    assert len(seq_lines[0]) == 5
