# Sequence Representation in the Three-Phase Approach

How a sequence is represented from root creation through final FASTA output, and the data structures used at each stage.

## The Dual Coordinate System

SIMO tracks two independent things across two passes over the tree:

- **Position identity** — which sites are homologous across leaves. Each position carries an integer ID.
- **Residue identity** — which amino acid occupies each surviving position. Each position carries an integer index in the alphabet.

These never coexist on the same data structure. Phase 1 evolves position identity; Phase 2 evolves residue identity; Phase 3 stitches them together at the leaves.

## Phase 0: Initialization

The root sequence is a `SuperSequence` — a list of consecutive integer position IDs (e.g. `[0, 1, ..., L-1]` for `root_length=L`). These integers are abstract homology coordinates, not amino acids.

| Structure | Purpose |
|---|---|
| `SuperSequence` (defined in `src/simo/sequence.py`) | Global coordinate system. Append-only — never shrinks. Records every position that has ever existed across all branches. Maintains a position-map for O(1) lookup. |
| `Sequence` (same module) | Per-branch working copy. Supports insert and delete. Created from the root and copied/mutated along each branch. |

The root `SuperSequence` is created in `Simulator._create_root_sequence()` and then converted to a per-branch `Sequence` by `SuperSequence.to_sequence()` inside the evolver.

## Phase 1: Indel Simulation

`SequenceEvolver.evolve_branch()` takes a parent `Sequence` and the shared `SuperSequence`, runs a Gillespie loop over insertion and deletion events, and returns a child `Sequence`.

- **Insertions** (`SequenceEvolver._handle_insertion()`): new position IDs are minted starting from `SuperSequence.max_position + 1`. Both the branch `Sequence` and the global `SuperSequence` receive the new IDs at the same logical position.
- **Deletions** (`SequenceEvolver._handle_deletion()`): position IDs are removed from the branch `Sequence` only. The `SuperSequence` is never shrunk — deleted positions persist there forever, which is what lets gaps be inferred at the alignment step.

After the tree traversal, each leaf node holds a `Sequence` (a subset of position IDs from the `SuperSequence`).

### Alignment construction

`IndelPhase.generate_alignment_dict()` compares each leaf's positions against the `SuperSequence`. Positions present in the leaf become their string ID; positions absent become `-` (gap). The result is a dictionary mapping leaf name to a list of string IDs and gap characters.

### Placeholder conversion

`IndelPhase.generate_indel_placeholder_dict()` replaces every non-gap entry with `X`, producing a dictionary of `X`/`-` strings — the **indel MSA**. It encodes the gap pattern but carries no residue information.

## Phase 2: Substitution Simulation

`SubstitutionPhase.run()` operates on a fresh copy of the tree, with no indel state.

- A root amino acid sequence is sampled from the model's equilibrium frequencies as a list of amino acid indices (0–19 for protein), with length equal to the **full alignment length** — the column count of the indel MSA, not the original `root_length`.
- `SubstitutionEvolver.evolve_branch()` takes a list of amino acid indices and returns a list of amino acid indices. Pure index-space evolution; no position tracking.
- At the leaves, indices are converted to amino acid characters, producing a dictionary keyed by leaf name — the **substitution MSA**. Same length as the indel MSA, all amino acids, no gaps.

## Phase 3: Merge

`SequenceMerger.merge_indel_and_substitution_msas()` walks the indel and substitution MSAs column by column:

- `X` in the indel MSA → take the amino acid from the substitution MSA at that column.
- `-` in the indel MSA → emit `-`.

The result is a dictionary keyed by leaf name with the final aligned sequence (real amino acids and gaps).

## Final Output

The merged dictionary is wrapped in an `MSA` object (`src/simo/msa.py`). Gap-only columns are removed via `MSA.remove_gap_columns()`, and the alignment is serialized to FASTA via `MSA.to_fasta()` or `MSA.to_fasta_chunks()`. `alignment_io.write_msa()` writes the result to disk.

## Per-Stage Type Summary

| Stage | Element type | Represents |
|---|---|---|
| Root creation | `int` (position ID) | Global homology coordinates |
| Per-branch (indels) | `int` (position ID) | Surviving sites after indels on this branch |
| Indel alignment | `str` (ID or `-`) | Aligned position IDs with gaps |
| Indel placeholder MSA | `str` (`X` or `-`) | Gap pattern only |
| Root AA sampling | `int` (AA index 0–19) | Amino acid identity at root |
| Per-branch (subs) | `int` (AA index 0–19) | Evolved amino acids |
| Substitution MSA | `str` (AA character) | Full-length AA strings, no gaps |
| Merged MSA | `str` (AA or `-`) | Final aligned sequences |
| Output | FASTA `str` | Serialized alignment |

## Invariants

- `SuperSequence` is monotonically growing: `len(SuperSequence)` only increases over the lifetime of a simulation.
- A position ID, once minted, is never reused or reassigned to a different homology column.
- Before merging, the indel MSA and the substitution MSA have identical column counts and identical leaf keys.
- Position IDs (Phase 1) and amino acid indices (Phase 2) live in disjoint semantic domains. The merge step is the only place where the two coordinate systems meet.

## Related Documents

- `docs/three-phase-spec.md` — the correctness contract that the data flow above must satisfy.
- `docs/architecture.md` — module map and call graph.
- `docs/super_sequence_example.md` — worked example of how the `SuperSequence` evolves under inserts and deletes.
