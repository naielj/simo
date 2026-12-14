# Alignment Algorithm

SIMO generates multiple sequence alignments (MSAs) using an integer-based position tracking system that maintains evolutionary relationships through indel events. The algorithm ensures that homologous positions are correctly aligned across all sequences in the phylogeny.

## Integer-Based Sequence Representation

Unlike traditional string-based approaches, SIMO uses integer arrays to represent sequences:

- **Original positions**: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]` for a root sequence of length 10
- **Inserted positions**: `[10, 11, 12, 13, ...]` assigned sequentially as insertions occur
- **Memory efficiency**: Significant reduction compared to string sequences through dynamic dtype selection

## SuperSequence: The Evolutionary Record

The **SuperSequence** is the central data structure that tracks all positions that have ever existed during evolution:

### Initialization
```python
# Root sequence of length 10
original_sequence = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
super_sequence = SuperSequence([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
max_position = 9  # Highest position number used
```

### Key Properties
- **Never shrinks**: Only grows via insertions, maintains complete record
- **O(1) position lookup**: Fast position_map dictionary for efficient access
- **Duplicate prevention**: Fail-fast validation ensures data integrity
- **Position tracking**: Every position that ever existed remains traceable

### Insertion Events
When an insertion occurs:
1. **New positions created**: `max_position + 1`, `max_position + 2`, ...
2. **Both sequences updated**: Insert into current EvolvingSequence AND SuperSequence
3. **Position tracking maintained**: All positions remain traceable via position_map

```python
# Example: Insert 2 positions after position 2
# Before: evolving_seq = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
# After:  evolving_seq = [0, 1, 2, 10, 11, 3, 4, 5, 6, 7, 8, 9]
#         super_seq    = [0, 1, 2, 10, 11, 3, 4, 5, 6, 7, 8, 9]
```

### Deletion Events  
When a deletion occurs:
1. **EvolvingSequence modified**: Remove positions from branch sequence
2. **SuperSequence unchanged**: Maintains complete evolutionary record
3. **Homology preserved**: Deleted positions remain trackable in SuperSequence

```python
# Example: Delete positions 1, 2, and 10 from evolving sequence
# evolving_seq = [0, 11, 3, 4, 5, 6, 7, 8, 9]  # Positions removed
# super_seq    = [0, 1, 2, 10, 11, 3, 4, 5, 6, 7, 8, 9]  # Unchanged
```

## Alignment Generation Process

The MSA is generated through an efficient algorithm that aligns each evolved sequence against the SuperSequence:

### Step 1: Collect Leaf Sequences
```python
# After evolution, collect final EvolvingSequence objects from tree leaves
leaf_sequences = {
    'A': EvolvingSequence([0, 12, 12, 13, 3, 4, 5, 6, 7, 8, 11, 9]),  # 12 positions
    'B': EvolvingSequence([0, 12, 3, 4, 5, 6, 7, 8, 9])                # 9 positions  
}
super_sequence = SuperSequence([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13])  # 14 positions
```

### Step 2: Alignment Construction
For each sequence, create alignment by mapping against SuperSequence:

```python
# For each position in super_sequence, check if present in current sequence
for sequence_name, sequence in leaf_sequences.items():
    alignment = []
    seq_idx = 0
    
    # Map each position in super_sequence to either a value or gap
    for super_pos in range(len(super_sequence)):
        super_val = super_sequence[super_pos]
        
        if (seq_idx < len(sequence) and 
            sequence.data[seq_idx] == super_val):
            alignment.append(str(super_val))
            seq_idx += 1
        else:
            alignment.append("-")
    
    alignments[sequence_name] = alignment
```

### Step 3: Gap Column Removal
Remove columns that are gaps in ALL sequences:

```python
# Before gap removal (example):
# Super seq: [0, 1, 2, 10, 11, 3, 4, 5, 6, 7, 8, 12, 13, 9]
# Seq A:     [0, -, -, 10, 11, 3, 4, 5, 6, 7, 8, 12, 13, 9] 
# Seq B:     [0, -, -, -, -, 3, 4, 5, 6, 7, 8, 12, -, 9]

# Identify gap-only columns (positions 1, 2 in this example)
gap_columns = find_gap_only_columns(alignments)

# After gap removal:
# Seq A:     [0, 10, 11, 3, 4, 5, 6, 7, 8, 12, 13, 9]
# Seq B:     [0, -, -, 3, 4, 5, 6, 7, 8, 12, -, 9]
```

## FASTA Output Formatting

SIMO converts the integer alignment to appropriate FASTA format:

### Indel-Only Simulations (Default)
```fasta
>A
XXXXXXXXXXXX
>B
X--XXXXXXXXX
```

### With Sequence Alphabets
```fasta
>A (DNA)
ATCGATCGATCG
>B (DNA)
ATC---GATCGA

>A (Protein)
MKTLRNESAQIK
>B (Protein)
MKT---ESAQIK
```

## Performance Optimizations

The alignment algorithm includes several performance optimizations:

- **List-based operations**: Optimized for SIMO's frequent insertion/deletion patterns
- **O(1) position lookup**: SuperSequence position_map provides fast access
- **Memory efficiency**: Builds alignments without intermediate large arrays
- **Clean architecture**: Simplified implementation for better maintainability

## Biological Interpretation

The resulting alignment preserves evolutionary relationships:

- **Homologous positions**: Aligned across sequences based on common ancestry
- **Insertion events**: Shown as gaps in sequences that lack the insertion
- **Deletion events**: Positions missing from sequences but present in others
- **True evolutionary history**: Complete record maintained in SuperSequence

This integer-based approach ensures that the alignment accurately reflects the simulated evolutionary process while providing optimal computational performance for SIMO's specific use patterns.