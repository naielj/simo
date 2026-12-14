"""Sequence merger for combining indel and substitution MSAs."""
import logging
from typing import Dict

from simo.alphabet import get_alphabet

logger = logging.getLogger(__name__)

# Constants
ANCESTRAL_PLACEHOLDER = 'X'
GAP_CHARACTER = '-'

class SequenceMerger:
    """
    Merges indel and substitution MSAs to produce final combined alignment.
    
    This class implements the three-phase workflow's final step, combining
    the "Indel MSA" (with X placeholders and gaps) with the "Substitution MSA"
    (with actual amino acid characters) to produce the final realistic MSA.
    """
    
    def __init__(self):
        logger.debug("SequenceMerger initialized")
    
    def merge_indel_and_substitution_msas(self, 
                                         indel_msa: Dict[str, str], 
                                         substitution_msa: Dict[str, str]) -> Dict[str, str]:
        """
        Merge indel and substitution MSAs to produce final combined MSA.
        
        Args:
            indel_msa: Dictionary mapping sequence names to indel sequences (with X and -)
            substitution_msa: Dictionary mapping sequence names to substitution sequences (amino acids)
            
        Returns:
            Combined MSA with both indels and substitutions
        """
        if not indel_msa:
            raise ValueError("indel_msa cannot be empty")
        if not substitution_msa:
            raise ValueError("substitution_msa cannot be empty")
        
        # Validate that both MSAs have the same sequence names
        # Use sets only for the comparison; iterate over dict keys to preserve insertion order
        indel_names_set = set(indel_msa.keys())
        substitution_names_set = set(substitution_msa.keys())

        if indel_names_set != substitution_names_set:
            missing_in_substitution = indel_names_set - substitution_names_set
            missing_in_indel = substitution_names_set - indel_names_set
            error_msg = []
            if missing_in_substitution:
                error_msg.append(f"Missing in substitution MSA: {missing_in_substitution}")
            if missing_in_indel:
                error_msg.append(f"Missing in indel MSA: {missing_in_indel}")
            raise ValueError("; ".join(error_msg))

        combined_msa = {}

        for seq_name in indel_msa:
            indel_seq = indel_msa[seq_name]
            substitution_seq = substitution_msa[seq_name]
            
            combined_seq = self._merge_sequences(indel_seq, substitution_seq)
            combined_msa[seq_name] = combined_seq
            
            logger.debug("Merged %s: %d -> %d characters", seq_name, len(indel_seq), len(combined_seq))
        
        return combined_msa
    
    def _merge_sequences(self, indel_seq: str, substitution_seq: str) -> str:
        """
        Merge a single indel sequence with its corresponding substitution sequence.
        
        Algorithm:
        1. Iterate through both sequences position by position
        2. If indel character is '-' (gap), append '-' to result
        3. If indel character is 'X' (ancestral site), take character from substitution sequence at same position
        
        Args:
            indel_seq: Sequence with X placeholders and gaps
            substitution_seq: Sequence with actual amino acid characters (same length as indel_seq)
            
        Returns:
            Combined sequence with amino acids and gaps
        """
        if not indel_seq:
            raise ValueError("indel_seq cannot be empty")
        if not substitution_seq:
            raise ValueError("substitution_seq cannot be empty")
        
        # Both sequences should have the same length (alignment length L)
        if len(indel_seq) != len(substitution_seq):
            raise ValueError(
                f"Sequence length mismatch: indel_seq has {len(indel_seq)} characters, "
                f"substitution_seq has {len(substitution_seq)} characters"
            )
        
        result = []
        
        for i, indel_char in enumerate(indel_seq):
            if indel_char == GAP_CHARACTER:
                result.append(GAP_CHARACTER)
            elif indel_char == ANCESTRAL_PLACEHOLDER:
                # Take the amino acid from the same position in the substitution sequence
                result.append(substitution_seq[i])
            else:
                raise ValueError(f"Invalid character in indel sequence: '{indel_char}' (expected X or -)")
        
        return ''.join(result)
    
    def validate_merged_msa(self, merged_msa: Dict[str, str], sequence_type: str) -> bool:
        """
        Validate the merged MSA for consistency.

        Args:
            merged_msa: The merged MSA to validate
            sequence_type: Alphabet type ('protein' or 'dna')

        Returns:
            True if valid, raises ValueError if invalid
        """
        if not merged_msa:
            raise ValueError("merged_msa cannot be empty")

        # Check that all sequences have the same length
        seq_lengths = [len(seq) for seq in merged_msa.values()]
        if len(set(seq_lengths)) > 1:
            raise ValueError(f"Sequence length mismatch: {dict(zip(merged_msa.keys(), seq_lengths))}")

        # Derive valid characters from the alphabet for this sequence type
        alphabet = get_alphabet(sequence_type)
        if alphabet is None:
            raise ValueError(f"No alphabet defined for sequence_type '{sequence_type}'")
        valid_chars = set(alphabet) | {GAP_CHARACTER}

        for seq_name, sequence in merged_msa.items():
            invalid_chars = set(sequence) - valid_chars
            if invalid_chars:
                raise ValueError(f"Invalid characters in {seq_name}: {invalid_chars}")

        logger.debug("Merged MSA validated: %d sequences, length %d", len(merged_msa), seq_lengths[0])
        return True