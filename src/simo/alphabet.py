"""Defines alphabets for sequence manipulation.

Optimized conversion using direct numpy array lookup for both DNA and protein.
"""
import numpy as np
from typing import List, Union
from enum import IntEnum

DNA_ALPHABET = np.array(['A', 'C', 'G', 'T'])
PROTEIN_ALPHABET = np.array(['A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V'])

NUCLEOTIDE_NAMES = np.array(['A', 'C', 'G', 'T'])

AMINO_ACID_NAMES = np.array([
    'A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I',
    'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V'
])

class Nucleotide(IntEnum):
    """Efficient nucleotide to index mapping using IntEnum."""
    A = 0  # Adenine
    C = 1  # Cytosine
    G = 2  # Guanine
    T = 3  # Thymine

class AminoAcid(IntEnum):
    """Efficient amino acid to index mapping using IntEnum."""
    A = 0   # Alanine
    R = 1   # Arginine
    N = 2   # Asparagine
    D = 3   # Aspartic acid
    C = 4   # Cysteine
    Q = 5   # Glutamine
    E = 6   # Glutamic acid
    G = 7   # Glycine
    H = 8   # Histidine
    I = 9   # Isoleucine  # noqa: E741 - standard IUPAC amino acid code
    L = 10  # Leucine
    K = 11  # Lysine
    M = 12  # Methionine
    F = 13  # Phenylalanine
    P = 14  # Proline
    S = 15  # Serine
    T = 16  # Threonine
    W = 17  # Tryptophan
    Y = 18  # Tyrosine
    V = 19  # Valine

def get_alphabet(sequence_type):
    if sequence_type == 'dna':
        return DNA_ALPHABET
    elif sequence_type == 'protein':
        return PROTEIN_ALPHABET
    else:
        return None

def amino_acid_to_index(amino_acid: str) -> int:
    """Convert amino acid character to index (0-19) using efficient enum lookup."""
    try:
        return AminoAcid[amino_acid].value
    except KeyError:
        raise ValueError(f"Invalid amino acid: {amino_acid}")

def index_to_amino_acid(index: int) -> str:
    """Convert index (0-19) to amino acid character using efficient enum lookup."""
    try:
        return AminoAcid(index).name
    except ValueError:
        raise ValueError(f"Invalid amino acid index: {index}")

def indices_to_amino_acids_fast(indices: Union[List[int], np.ndarray]) -> str:
    """
    Fast vectorized conversion of amino acid indices to amino acid string.

    This is a performance-optimized replacement for:
    ''.join([index_to_amino_acid(idx) for idx in indices])

    Uses direct numpy array indexing instead of individual enum lookups,
    providing significant speedup for large sequences.

    Args:
        indices: List or numpy array of amino acid indices (0-19)

    Returns:
        String of amino acid characters

    Raises:
        ValueError: If any index is out of valid range (0-19)
    """
    if isinstance(indices, list):
        indices = np.array(indices)

    if len(indices) == 0:
        return ""

    # Validate indices range
    if np.any((indices < 0) | (indices >= 20)):
        invalid_indices = indices[(indices < 0) | (indices >= 20)]
        raise ValueError(f"Invalid amino acid indices: {invalid_indices}")

    # Direct array lookup - O(1) operation instead of O(n) enum calls
    return "".join(AMINO_ACID_NAMES[indices])

def nucleotide_to_index(nucleotide: str) -> int:
    """Convert nucleotide character to index (0-3) using efficient enum lookup."""
    try:
        return Nucleotide[nucleotide].value
    except KeyError:
        raise ValueError(f"Invalid nucleotide: {nucleotide}")

def index_to_nucleotide(index: int) -> str:
    """Convert index (0-3) to nucleotide character using efficient enum lookup."""
    try:
        return Nucleotide(index).name
    except ValueError:
        raise ValueError(f"Invalid nucleotide index: {index}")

def indices_to_nucleotides_fast(indices: Union[List[int], np.ndarray]) -> str:
    """
    Fast vectorized conversion of nucleotide indices to nucleotide string.

    Uses direct numpy array indexing instead of individual enum lookups,
    providing significant speedup for large sequences.

    Args:
        indices: List or numpy array of nucleotide indices (0-3)

    Returns:
        String of nucleotide characters

    Raises:
        ValueError: If any index is out of valid range (0-3)
    """
    if isinstance(indices, list):
        indices = np.array(indices)

    if len(indices) == 0:
        return ""

    if np.any((indices < 0) | (indices >= 4)):
        invalid_indices = indices[(indices < 0) | (indices >= 4)]
        raise ValueError(f"Invalid nucleotide indices: {invalid_indices}")

    return "".join(NUCLEOTIDE_NAMES[indices])
