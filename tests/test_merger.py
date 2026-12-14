
import pytest
from simo.merger import SequenceMerger

@pytest.fixture
def merger():
    return SequenceMerger()

def test_merge_sequences(merger):
    indel_msa = {"seq1": "X-X-XX-"}
    sub_msa = {"seq1": "ARGNDTQ"}  # Same length as indel_seq (7 characters)
    result = merger.merge_indel_and_substitution_msas(indel_msa, sub_msa)
    assert result["seq1"] == "A-G-DT-"

def test_merge_msas(merger):
    indel_msa = {"A": "X-X", "B": "-XX"}
    sub_msa = {"A": "ARG", "B": "NDE"} # Same length as indel sequences (3 characters)
    expected_msa = {"A": "A-G", "B": "-DE"}
    result_msa = merger.merge_indel_and_substitution_msas(indel_msa, sub_msa)
    assert result_msa == expected_msa

def test_merge_msas_key_mismatch(merger):
    indel_msa = {"A": "X-X", "B": "-XX"}
    sub_msa = {"A": "ARG", "C": "NDE"} # Key C instead of B
    with pytest.raises(ValueError):
        merger.merge_indel_and_substitution_msas(indel_msa, sub_msa)

def test_merge_sequences_length_mismatch(merger):
    indel_msa = {"seq1": "X-X"}
    sub_msa = {"seq1": "ARNG"}  # Different length - should raise ValueError
    with pytest.raises(ValueError, match="Sequence length mismatch"):
        merger.merge_indel_and_substitution_msas(indel_msa, sub_msa)

def test_validate_merged_msa_protein(merger):
    valid_msa = {"A": "A-R", "B": "-ND"}
    assert merger.validate_merged_msa(valid_msa, "protein") is True

def test_validate_merged_msa_length_mismatch(merger):
    invalid_msa = {"A": "A-R", "B": "-NDG"}
    with pytest.raises(ValueError):
        merger.validate_merged_msa(invalid_msa, "protein")

def test_validate_merged_msa_invalid_chars_protein(merger):
    invalid_msa = {"A": "A-X", "B": "-ND"}
    with pytest.raises(ValueError):
        merger.validate_merged_msa(invalid_msa, "protein")

def test_validate_merged_msa_dna(merger):
    valid_msa = {"A": "A-C", "B": "-GT"}
    assert merger.validate_merged_msa(valid_msa, "dna") is True

def test_validate_merged_msa_dna_rejects_protein_chars(merger):
    # 'R' is a valid amino acid but not a valid nucleotide
    invalid_msa = {"A": "A-R", "B": "-GT"}
    with pytest.raises(ValueError, match="Invalid characters"):
        merger.validate_merged_msa(invalid_msa, "dna")

def test_validate_merged_msa_unknown_sequence_type(merger):
    msa = {"A": "ACG", "B": "ACG"}
    with pytest.raises(ValueError, match="No alphabet defined"):
        merger.validate_merged_msa(msa, "rna")


def test_merge_msas_preserves_insertion_order(merger):
    """Output key order must match indel_msa insertion order."""
    names = [f"seq{i}" for i in range(20)]
    indel_msa = {name: "X-X" for name in names}
    sub_msa = {name: "ARG" for name in names}

    result = merger.merge_indel_and_substitution_msas(indel_msa, sub_msa)
    assert list(result.keys()) == names
