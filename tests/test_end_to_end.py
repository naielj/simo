"""End-to-end tests for the full simulation pipeline.

Each test runs a complete simulation (config -> tree -> evolve -> MSA -> FASTA)
and validates output structure and character alphabets.
"""

from simo.simulator import Simulator
from simo.config import SimulationConfig
from simo.msa import MSA

AMINO_ACIDS = set("ARNDCQEGHILKMFPSTWYV")
AMINO_ACIDS_AND_GAPS = AMINO_ACIDS | {"-"}
PLACEHOLDER_AND_GAPS = {"X", "-"}


def _parse_fasta(fasta: str) -> dict[str, str]:
    """Parse a FASTA string into a {name: sequence} dict.

    Handles multi-line sequences and trailing whitespace.
    """
    seqs: dict[str, str] = {}
    current: str | None = None
    for line in fasta.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            current = line[1:]
            seqs[current] = ""
        elif current is not None:
            seqs[current] += line
    return seqs


def _assert_fasta_alignment(
    seqs: dict[str, str],
    expected_taxa: set[str],
    allowed_chars: set[str],
) -> None:
    assert set(seqs) == expected_taxa
    lengths = {len(seq) for seq in seqs.values()}
    assert len(lengths) == 1

    for seq in seqs.values():
        assert seq
        assert set(seq).issubset(allowed_chars)
        assert any(char != "-" for char in seq)


def test_indel_only_simulation_complete():
    """Test complete indel-only simulation produces correct output."""
    config = SimulationConfig(
        tree="(A:0.5,B:0.5);",
        root_length=20,
        insertion_rate=0.1,
        deletion_rate=0.1,
        sequence_type='string',
        enable_substitutions=False,
        random_seed=42
    )

    simulator = Simulator(config)
    msa = simulator.run_simulation()

    assert isinstance(msa, MSA)
    assert len(msa.alignments) == 2

    seqs = _parse_fasta(msa.to_fasta())
    _assert_fasta_alignment(seqs, {"A", "B"}, PLACEHOLDER_AND_GAPS)


def test_three_phase_simulation_complete():
    """Test complete three-phase simulation with substitutions."""
    config = SimulationConfig(
        tree="(A:0.1,B:0.1);",
        root_length=30,
        insertion_rate=0.1,
        deletion_rate=0.1,
        sequence_type='protein',
        enable_substitutions=True,
        substitution_rate=1.0,
        substitution_model='jtt',
        random_seed=42
    )

    simulator = Simulator(config)
    msa = simulator.run_simulation()

    assert isinstance(msa, MSA)
    assert len(msa.alignments) == 2

    seqs = _parse_fasta(msa.to_fasta())
    _assert_fasta_alignment(seqs, {"A", "B"}, AMINO_ACIDS_AND_GAPS)


def test_dna_simulation_output():
    """Test DNA simulation produces correct nucleotide output."""
    config = SimulationConfig(
        tree="(A:0.1,B:0.1);",
        root_length=50,
        insertion_rate=0.05,
        deletion_rate=0.05,
        sequence_type='dna',
        enable_substitutions=False,
        random_seed=42
    )

    simulator = Simulator(config)
    msa = simulator.run_simulation()

    seqs = _parse_fasta(msa.to_fasta())
    # Without substitutions enabled, DNA output uses placeholder positions (X) plus gaps.
    _assert_fasta_alignment(seqs, {"A", "B"}, PLACEHOLDER_AND_GAPS)


def test_large_tree_simulation():
    """Test simulation with larger tree."""
    config = SimulationConfig(
        tree="((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);",
        root_length=25,
        insertion_rate=0.1,
        deletion_rate=0.1,
        sequence_type='protein',
        enable_substitutions=True,
        random_seed=42
    )

    simulator = Simulator(config)
    msa = simulator.run_simulation()

    assert len(msa.alignments) == 4
    seqs = _parse_fasta(msa.to_fasta())
    assert set(seqs) == {"A", "B", "C", "D"}

    # All sequences should have same length after alignment
    _assert_fasta_alignment(seqs, {"A", "B", "C", "D"}, AMINO_ACIDS_AND_GAPS)


def test_amino_acid_three_phase_simulation():
    """Test three-phase simulation produces valid protein MSA."""
    config = SimulationConfig(
        tree="(A:0.1,B:0.1);",
        root_length=10,
        sequence_type='protein',
        substitution_model='jtt',
        enable_substitutions=True,
        substitution_rate=1.0,
        insertion_rate=0.1,
        deletion_rate=0.1,
        random_seed=42,
    )

    simulator = Simulator(config)
    msa = simulator.run_simulation()

    assert isinstance(msa, MSA)
    assert len(msa.alignments) == 2
    assert msa.sequence_type == "protein"
    seqs = _parse_fasta(msa.to_fasta())
    _assert_fasta_alignment(seqs, {"A", "B"}, AMINO_ACIDS_AND_GAPS)
