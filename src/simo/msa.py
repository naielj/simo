"""Multiple sequence alignment (MSA) container and utilities.

Provides FASTA export and efficient gap-only column removal.
"""
import logging
from typing import Any, Dict, Iterator, List
from simo.alphabet import get_alphabet
import numpy as np

logger = logging.getLogger(__name__)


class MSA:
    """
    A class for multiple sequence alignment (MSA) manipulation and
    analysis.

    This class represents a multiple sequence alignment (MSA) and provides
    methods to manipulate the alignment, remove certain columns, and convert
    the alignment into different formats like FASTA. It is designed to ensure
    that all sequences maintain consistent lengths during initialization.
    """

    def __init__(self, alignments: Dict[str, Any], sequence_type: str = 'string'):
        if not alignments:
            raise ValueError("Empty alignment dictionary")
        lengths = {len(seq) for seq in alignments.values()}
        if len(lengths) > 1:
            raise ValueError("Inconsistent sequence lengths in alignment")
        self.alignments = alignments
        self.sequence_type = sequence_type
        self.alphabet = get_alphabet(sequence_type)

    def remove_gap_columns(self) -> None:
        """Remove columns that consist entirely of gaps."""
        if not self.alignments:
            return

        sequence_length = len(next(iter(self.alignments.values())))
        gap_columns = self._find_gap_columns()
        if not gap_columns:
            return

        # Pre-compute indices to keep once; using a set here avoids O(k) list membership
        # during per-sequence filtering (major runtime win for large alignments).
        gap_set = set(gap_columns)
        keep_indices = [i for i in range(sequence_length) if i not in gap_set]

        for name, sequence in self.alignments.items():
            self.alignments[name] = [sequence[i] for i in keep_indices]

    def _find_gap_columns(self, gap_char: str = "-") -> List[int]:
        if not self.alignments or not any(self.alignments.values()):
            return []
        sequence_length = len(next(iter(self.alignments.values())))

        # Track which columns are still "gap-only candidates". A column is gap-only
        # if *every* sequence has a gap at that position. We flip candidates to
        # non-gap as soon as we see any non-gap character in any sequence.
        gap_only = bytearray(b"\x01") * sequence_length
        remaining = sequence_length

        for sequence in self.alignments.values():
            for i, char in enumerate(sequence):
                if gap_only[i] and char != gap_char:
                    gap_only[i] = 0
                    remaining -= 1
                    if remaining == 0:
                        return []

        return [i for i, is_gap_only in enumerate(gap_only) if is_gap_only]

    def to_fasta(self) -> str:
        """Convert alignment to FASTA format"""
        formatted = []
        for name, sequence in self.alignments.items():
            formatted.append(f">{name}")
            
            # Check if sequence contains actual amino acids/nucleotides (strings)
            if all(isinstance(s, str) and (s == '-' or s.isalpha()) for s in sequence):
                # Already in final format (e.g., from three-phase simulation)
                formatted_seq = ''.join(sequence)
            elif all(isinstance(s, str) and (s == '-' or s.isdigit()) for s in sequence):
                # String digits - when no alphabet specified, use 'X' placeholders for indel-only simulation
                if self.alphabet is None:
                    # No specific alphabet - use 'X' placeholders for position identifiers
                    formatted_seq = ''.join('X' if s.isdigit() else s for s in sequence)
                else:
                    # Specific alphabet - use 'X' placeholders for invalid indices
                    formatted_seq = ''.join('X' if s.isdigit() else s for s in sequence)
            elif self.alphabet is not None:
                # Use alphabet mapping for integer sequences
                formatted_seq = []
                for s in sequence:
                    if s == "-" or s == -1:
                        formatted_seq.append("-")
                    elif isinstance(s, (int, np.integer)):
                        if 0 <= s < len(self.alphabet):
                            formatted_seq.append(self.alphabet[s])
                        else:
                            formatted_seq.append("X")  # Unknown position
                    else:
                        formatted_seq.append(str(s))
                formatted_seq = ''.join(formatted_seq)
            else:
                # No alphabet - use 'X' placeholders for integer positions
                formatted_seq = []
                for s in sequence:
                    if s == "-" or s == -1:
                        formatted_seq.append("-")
                    elif isinstance(s, (int, np.integer)):
                        formatted_seq.append("X")  # 'X' placeholder for position indices
                    else:
                        formatted_seq.append(str(s))
                formatted_seq = ''.join(formatted_seq)
            
            formatted.append(formatted_seq)
        return "\n".join(formatted)

    def to_fasta_chunks(self) -> Iterator[str]:
        """
        Convert alignment to FASTA format as streaming chunks.
        
        Memory-efficient alternative to to_fasta() that yields chunks
        instead of building the entire string in memory.
        
        Yields:
            str: FASTA format chunks (headers and sequences)
        """
        for name, sequence in self.alignments.items():
            yield f">{name}\n"
            
            # Format sequence using same logic as to_fasta()
            if all(isinstance(s, str) and (s == '-' or s.isalpha()) for s in sequence):
                # Already in final format (e.g., from three-phase simulation)
                yield ''.join(sequence)
            elif all(isinstance(s, str) and (s == '-' or s.isdigit()) for s in sequence):
                # String digits - when no alphabet specified, use 'X' placeholders for indel-only simulation
                if self.alphabet is None:
                    # No specific alphabet - use 'X' placeholders for position identifiers
                    yield ''.join('X' if s.isdigit() else s for s in sequence)
                else:
                    # Specific alphabet - use 'X' placeholders for invalid indices
                    yield ''.join('X' if s.isdigit() else s for s in sequence)
            elif self.alphabet is not None:
                # Use alphabet mapping for integer sequences
                formatted_seq = []
                for s in sequence:
                    if s == "-" or s == -1:
                        formatted_seq.append("-")
                    elif isinstance(s, (int, np.integer)):
                        if 0 <= s < len(self.alphabet):
                            formatted_seq.append(self.alphabet[s])
                        else:
                            formatted_seq.append("X")  # Unknown position
                    else:
                        formatted_seq.append(str(s))
                yield ''.join(formatted_seq)
            else:
                # No alphabet - use 'X' placeholders for integer positions
                formatted_seq = []
                for s in sequence:
                    if s == "-" or s == -1:
                        formatted_seq.append("-")
                    elif isinstance(s, (int, np.integer)):
                        formatted_seq.append("X")  # 'X' placeholder for position indices
                    else:
                        formatted_seq.append(str(s))
                yield ''.join(formatted_seq)
            
            yield "\n"

    @classmethod
    def from_dict(cls, alignment_dict: Dict[str, Any], sequence_type: str = 'string') -> "MSA":
        return cls(alignment_dict, sequence_type)
