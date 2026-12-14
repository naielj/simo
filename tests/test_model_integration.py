"""End-to-end integration tests for substitution models.

Parametrized over all four models (JTT, LG, WAG, JC) to verify the complete
simulation pipeline produces valid alignments. Replaces the per-model
test_wag_integration.py and test_lg_integration.py files.
"""

import pytest

from simo.config import SimulationConfig
from simo.msa import MSA
from simo.simulator import Simulator

PROTEIN_ALPHABET = set("ACDEFGHIKLMNPQRSTVWY")
DNA_ALPHABET = set("ACGT")
ALPHABETS = {
    "protein": PROTEIN_ALPHABET,
    "dna": DNA_ALPHABET,
}

# (model_name, sequence_type) pairs for parametrization
ALL_MODELS = [
    pytest.param("jtt", "protein", id="jtt"),
    pytest.param("lg", "protein", id="lg"),
    pytest.param("wag", "protein", id="wag"),
    pytest.param("jc", "dna", id="jc"),
]


def _sequence_text(sequence: str | list[str]) -> str:
    return "".join(sequence) if isinstance(sequence, list) else sequence


def _assert_alignment_contract(
    msa: MSA,
    expected_taxa: set[str],
    alphabet: set[str],
    expected_length: int | None = None,
    allow_gaps: bool = False,
) -> None:
    assert set(msa.alignments) == expected_taxa

    sequences = [_sequence_text(seq) for seq in msa.alignments.values()]
    lengths = {len(seq) for seq in sequences}
    assert len(lengths) == 1
    if expected_length is not None:
        assert lengths == {expected_length}

    allowed = alphabet | ({"-"} if allow_gaps else set())
    for seq in sequences:
        assert seq
        assert set(seq).issubset(allowed)
        assert any(char != "-" for char in seq)


class TestModelSimulation:
    """Complete simulation pipeline tests for all substitution models."""

    @pytest.mark.parametrize("model_name, seq_type", ALL_MODELS)
    def test_substitution_only_simulation(self, model_name, seq_type):
        """Substitution-only simulation produces correct number of equal-length sequences."""
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.5,B:0.5);",
            random_seed=42,
            root_length=100,
            sequence_type=seq_type,
            substitution_model=model_name,
            substitution_algorithm='matrix',
            enable_substitutions=True,
        )

        msa = Simulator(config).run_simulation()
        _assert_alignment_contract(
            msa,
            expected_taxa={"A", "B"},
            alphabet=ALPHABETS[seq_type],
            expected_length=100,
        )

    @pytest.mark.parametrize("model_name, seq_type", ALL_MODELS)
    def test_gamma_rate_variation(self, model_name, seq_type):
        """Model works with gamma-distributed rate variation."""
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.1,B:0.1);",
            random_seed=123,
            root_length=50,
            sequence_type=seq_type,
            substitution_model=model_name,
            enable_substitutions=True,
            enable_substitution_rate_variation=True,
            gamma_alpha=0.5,
            gamma_categories=4,
        )

        msa = Simulator(config).run_simulation()
        _assert_alignment_contract(
            msa,
            expected_taxa={"A", "B"},
            alphabet=ALPHABETS[seq_type],
            expected_length=50,
        )

    @pytest.mark.parametrize("model_name, seq_type", ALL_MODELS)
    def test_reproducibility(self, model_name, seq_type):
        """Same seed produces identical alignments."""
        def build_config() -> SimulationConfig:
            return SimulationConfig(
                insertion_rate=0.0,
                deletion_rate=0.0,
                tree="(A:0.2,B:0.2);",
                random_seed=789,
                root_length=100,
                sequence_type=seq_type,
                substitution_model=model_name,
                enable_substitutions=True,
            )

        msa1 = Simulator(build_config()).run_simulation()
        msa2 = Simulator(build_config()).run_simulation()
        assert msa1.alignments == msa2.alignments

    @pytest.mark.parametrize("model_name, seq_type", ALL_MODELS)
    def test_with_indels_and_substitutions(self, model_name, seq_type):
        """Combined indel + substitution simulation produces non-empty sequences."""
        config = SimulationConfig(
            insertion_rate=0.1,
            deletion_rate=0.1,
            tree="(A:0.1,B:0.1);",
            random_seed=456,
            root_length=50,
            sequence_type=seq_type,
            substitution_model=model_name,
            substitution_algorithm='matrix',
            enable_substitutions=True,
        )

        msa = Simulator(config).run_simulation()
        _assert_alignment_contract(
            msa,
            expected_taxa={"A", "B"},
            alphabet=ALPHABETS[seq_type],
            allow_gaps=True,
        )

    @pytest.mark.parametrize("model_name, seq_type", ALL_MODELS)
    def test_gillespie_algorithm(self, model_name, seq_type):
        """Gillespie substitution algorithm produces valid sequences."""
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.05,B:0.05);",
            random_seed=999,
            root_length=30,
            sequence_type=seq_type,
            substitution_model=model_name,
            substitution_algorithm='gillespie',
            enable_substitutions=True,
        )

        msa = Simulator(config).run_simulation()
        _assert_alignment_contract(
            msa,
            expected_taxa={"A", "B"},
            alphabet=ALPHABETS[seq_type],
            expected_length=30,
        )

    @pytest.mark.parametrize("model_name, seq_type", ALL_MODELS)
    def test_complex_tree(self, model_name, seq_type):
        """Multi-taxon tree produces correct leaf set."""
        config = SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="((A:0.1,B:0.1):0.2,(C:0.15,D:0.15):0.15);",
            random_seed=111,
            root_length=40,
            sequence_type=seq_type,
            substitution_model=model_name,
            enable_substitutions=True,
        )

        msa = Simulator(config).run_simulation()
        _assert_alignment_contract(
            msa,
            expected_taxa={"A", "B", "C", "D"},
            alphabet=ALPHABETS[seq_type],
            expected_length=40,
        )

    @pytest.mark.parametrize("model_name, seq_type", ALL_MODELS)
    def test_matrix_vs_gillespie_both_valid(self, model_name, seq_type):
        """Both substitution algorithms produce valid equal-length sequences."""
        msa_matrix = Simulator(SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.1,B:0.1);",
            random_seed=222,
            root_length=50,
            sequence_type=seq_type,
            substitution_model=model_name,
            substitution_algorithm='matrix',
            enable_substitutions=True,
        )).run_simulation()

        msa_gillespie = Simulator(SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.1,B:0.1);",
            random_seed=333,
            root_length=50,
            sequence_type=seq_type,
            substitution_model=model_name,
            substitution_algorithm='gillespie',
            enable_substitutions=True,
        )).run_simulation()

        _assert_alignment_contract(
            msa_matrix,
            expected_taxa={"A", "B"},
            alphabet=ALPHABETS[seq_type],
            expected_length=50,
        )
        _assert_alignment_contract(
            msa_gillespie,
            expected_taxa={"A", "B"},
            alphabet=ALPHABETS[seq_type],
            expected_length=50,
        )

    @pytest.mark.parametrize("model_name, seq_type", ALL_MODELS)
    def test_rate_variation_produces_valid_sequences(self, model_name, seq_type):
        """Both with and without rate variation produce valid sequences."""
        msa_uniform = Simulator(SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.5,B:0.5);",
            random_seed=444,
            root_length=200,
            sequence_type=seq_type,
            substitution_model=model_name,
            enable_substitutions=True,
            enable_substitution_rate_variation=False,
        )).run_simulation()

        msa_gamma = Simulator(SimulationConfig(
            insertion_rate=0.0,
            deletion_rate=0.0,
            tree="(A:0.5,B:0.5);",
            random_seed=444,
            root_length=200,
            sequence_type=seq_type,
            substitution_model=model_name,
            enable_substitutions=True,
            enable_substitution_rate_variation=True,
            gamma_alpha=0.3,
            gamma_categories=4,
        )).run_simulation()

        _assert_alignment_contract(
            msa_uniform,
            expected_taxa={"A", "B"},
            alphabet=ALPHABETS[seq_type],
            expected_length=200,
        )
        _assert_alignment_contract(
            msa_gamma,
            expected_taxa={"A", "B"},
            alphabet=ALPHABETS[seq_type],
            expected_length=200,
        )
        assert msa_uniform.alignments != msa_gamma.alignments
