"""Centralized I/O facade for MSA writing with multiple output modes.

Replaces scattered AlignmentIO methods with unified interface.
"""
from pathlib import Path
from typing import Optional
from simo.msa import MSA
from simo.io_mode import OutputMode
from simo.utils import atomic_write, aggregated_writer
import logging

logger = logging.getLogger(__name__)


def write_msa(
    msa: MSA,
    output_dir: Path,
    simulation_index: int,
    mode: OutputMode,
    *,
    tree_name: str = "tree",
    include_root: bool = False,
    include_unaligned: bool = False,
    root_sequence=None,
    sequence_type: str = "string",
    output_filename: Optional[str] = None
) -> None:
    """
    Write MSA using specified output mode.

    This is the unified entry point for all MSA writing operations,
    replacing the scattered methods in the old AlignmentIO class.

    Args:
        msa: Multiple sequence alignment to write
        output_dir: Output directory path
        simulation_index: Index of current simulation (for filename)
        mode: Output mode (SPLIT, AGGREGATE, or NONE)
        tree_name: Name prefix for aggregate files (default: "tree")
        include_root: Whether to write root sequence file
        include_unaligned: Whether to write unaligned sequences
        root_sequence: Root sequence data (if include_root=True)
        sequence_type: Type of sequences for formatting
        output_filename: Optional custom filename for aggregate mode
    """
    if mode == OutputMode.NONE:
        logger.debug("Output mode NONE: skipping file write for simulation %d", simulation_index)
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    if mode == OutputMode.SPLIT:
        _write_split_mode(
            msa, output_dir, simulation_index,
            include_root, include_unaligned,
            root_sequence, sequence_type
        )
    elif mode == OutputMode.AGGREGATE:
        _write_aggregate_mode(
            msa, output_dir, simulation_index, tree_name,
            include_root, include_unaligned,
            root_sequence, sequence_type,
            output_filename=output_filename
        )
    else:
        raise ValueError(f"Unknown output mode: {mode}")


def _write_split_mode(
    msa: MSA,
    output_dir: Path,
    simulation_index: int,
    include_root: bool,
    include_unaligned: bool,
    root_sequence,
    sequence_type: str
) -> None:
    """Write MSA in SPLIT mode - separate file per simulation"""
    # Main alignment file
    alignment_file = output_dir / f"msa_{simulation_index}.fasta"
    logger.debug("Writing MSA to: %s", alignment_file)
    atomic_write(alignment_file, msa.to_fasta_chunks())
    
    # Optional root sequence file
    if include_root and root_sequence is not None:
        root_file = output_dir / f"root_sequence_{simulation_index}.fasta"
        logger.debug("Writing root sequence to: %s", root_file)
        formatted_root = _format_root_sequence(root_sequence, sequence_type)
        atomic_write(root_file, [f">ROOT\n{formatted_root}\n"])
    
    # Optional unaligned sequences file
    if include_unaligned:
        unaligned_file = output_dir / f"unaligned_sequences_{simulation_index}.fasta"
        logger.debug("Writing unaligned sequences to: %s", unaligned_file)
        unaligned_content = _format_unaligned_sequences(msa)
        atomic_write(unaligned_file, [unaligned_content])


def _validate_output_filename(filename: str) -> None:
    """Validate output filename for path traversal attacks.

    Args:
        filename: The filename to validate.

    Raises:
        ValueError: If filename contains path traversal or separator characters.
    """
    import os
    if os.path.isabs(filename):
        raise ValueError(f"output_filename must not be an absolute path: {filename}")
    if ".." in filename:
        raise ValueError(f"output_filename must not contain path traversal: {filename}")
    if os.sep in filename or "/" in filename:
        raise ValueError(f"output_filename must not contain path separators: {filename}")


def _write_aggregate_mode(
    msa: MSA,
    output_dir: Path,
    simulation_index: int,
    tree_name: str,
    include_root: bool,
    include_unaligned: bool,
    root_sequence,
    sequence_type: str,
    output_filename: Optional[str] = None
) -> None:
    """Write MSA in AGGREGATE mode - append to single file"""
    # Use custom filename if provided, otherwise default naming
    if output_filename:
        _validate_output_filename(output_filename)
        aggregate_file = output_dir / output_filename
    else:
        aggregate_file = output_dir / f"{tree_name}_all_msas.fasta"

    # Check if user wants compression (could be extended to CLI option)
    if aggregate_file.with_suffix('.fasta.gz').exists():
        aggregate_file = aggregate_file.with_suffix('.fasta.gz')
    
    logger.debug("Appending MSA %d to: %s", simulation_index, aggregate_file)
    
    with aggregated_writer(aggregate_file) as f:
        # Write simulation header
        f.write(f"# Simulation {simulation_index}\n")
        for chunk in msa.to_fasta_chunks():
            f.write(chunk)
        f.write("\n")  # Separator between simulations
        
        # Optional sections
        if include_root and root_sequence is not None:
            f.write(f"# Root sequence for simulation {simulation_index}\n")
            formatted_root = _format_root_sequence(root_sequence, sequence_type)
            f.write(f">ROOT_{simulation_index}\n{formatted_root}\n\n")
        
        if include_unaligned:
            f.write(f"# Unaligned sequences for simulation {simulation_index}\n")
            unaligned_content = _format_unaligned_sequences(msa)
            f.write(unaligned_content)
            f.write("\n")


def _format_root_sequence(root_sequence, sequence_type: str) -> str:
    """Format root sequence for output (extracted from old write_root_sequence logic)"""
    # If root sequence is already a string (properly formatted), return as-is
    if isinstance(root_sequence, str):
        return root_sequence
    
    if hasattr(root_sequence, 'original_data'):
        # Handle legacy sequence objects with original_data attribute
        raw_sequence = root_sequence.original_data
        if sequence_type == 'protein':
            from simo.alphabet import get_alphabet
            alphabet = get_alphabet(sequence_type)
            if alphabet is not None:
                return ''.join(alphabet[aa] if 0 <= aa < len(alphabet) else 'X' 
                             for aa in raw_sequence)
            else:
                return ''.join('X' for _ in raw_sequence)
        else:
            return ''.join('X' for _ in raw_sequence)
    elif sequence_type == 'protein' and hasattr(root_sequence, '__iter__'):
        from simo.alphabet import get_alphabet
        alphabet = get_alphabet(sequence_type)
        if alphabet is not None:
            return ''.join(alphabet[aa] if 0 <= aa < len(alphabet) else 'X' 
                         for aa in root_sequence)
        else:
            return ''.join('X' for _ in root_sequence)
    else:
        # For string/numeric sequences, use 'X' placeholders
        if hasattr(root_sequence, '__iter__') and not isinstance(root_sequence, str):
            return ''.join('X' for _ in root_sequence)
        else:
            return str(root_sequence)


def _format_unaligned_sequences(msa: MSA) -> str:
    """Format unaligned sequences (extracted from old write_unaligned_sequences logic)"""
    import numpy as np
    
    lines = []
    for name, sequence in msa.alignments.items():
        # Remove all gap characters ('-') from the sequence
        if isinstance(sequence, list):
            ungapped_chars = [char for char in sequence if char != '-']
        else:
            ungapped_chars = [char for char in str(sequence) if char != '-']
        
        # Format the sequence for output using the same logic as MSA.to_fasta()
        if msa.sequence_type == 'protein' and msa.alphabet is not None:
            # Convert numeric sequence to amino acids
            formatted_seq = []
            for char in ungapped_chars:
                if isinstance(char, str) and char.isalpha():
                    formatted_seq.append(char)  # Already amino acid
                elif isinstance(char, (int, np.integer)):
                    if 0 <= char < len(msa.alphabet):
                        formatted_seq.append(msa.alphabet[char])
                    else:
                        formatted_seq.append("X")
                else:
                    formatted_seq.append(str(char))
            formatted_seq = ''.join(formatted_seq)
        else:
            # For string/numeric sequences, use appropriate formatting
            if all(isinstance(char, str) and char.isalpha() for char in ungapped_chars):
                formatted_seq = ''.join(ungapped_chars)
            else:
                # Use 'X' placeholders for numeric positions  
                formatted_seq = ''.join('X' if not isinstance(char, str) or not char.isalpha() 
                                      else char for char in ungapped_chars)
        
        lines.append(f">{name}\n{formatted_seq}\n")
    
    return ''.join(lines)