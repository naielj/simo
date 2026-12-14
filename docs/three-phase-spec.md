# SIMO three-phase specification

This document specifies SIMO’s **three-phase** workflow: **(1) indels**, **(2) substitutions**, **(3) merge**.
It is intended to be the contract for correctness and a reference for validation work.

Related docs:
- `validation/2026-02-23_validation_three_phase_vs_alisim.md` (validation contract and AliSim comparison plan)
- `docs/alignment_algorithm.md` and `docs/super_sequence_example.md` (position-tracking alignment)
- `docs/mathematical_foundation.md` (Gillespie, Zipf indels, CTMC substitutions)
- `docs/simulator_tree_example.svg` (worked illustration)

Non-goal: this spec does **not** describe SIMO’s **unified** mode (`evolution_mode="unified"`), which is an alternative workflow.

---

## Definitions and notation

- **Tree**: rooted phylogeny with non-negative branch lengths; leaves have unique names.
- **Root length** (`L0`): number of ancestral sites at the root at time 0.
- **Position id**: a non-negative integer representing a homology class (a “site identity”).
  - Root positions are `0..L0-1`.
  - Inserted positions are assigned fresh integers `>= L0`.
- **SuperSequence** (`S`): global, append-only list of all position ids that have ever existed, in a single total order.
  - Length `|S|` is the **alignment coordinate length** after the indel phase.
- **Leaf position sequence** (`Li`): at each leaf `i`, a list of position ids that remain present after indels.
- **Indel mask MSA** (`Mi`): for each leaf `i`, a string over `{X,-}` of length `|S|` that marks which supersequence positions are present (`X`) vs absent (`-`).
- **Substitution MSA** (`Ai`): for each leaf `i`, a string over the chosen alphabet (DNA/protein) of length `|S|`.
- **Merged MSA** (`Ci`): for each leaf `i`, a string over the chosen alphabet plus `-`, of length `|S|` (before optional gap-only column removal).

Implementation entrypoints:
- Orchestrator: `src/simo/simulator.py` (`Simulator._run_three_phase_simulation()`)
- Indel phase: `src/simo/phases/indel_phase.py`
- Substitution phase: `src/simo/phases/substitution_phase.py`
- Merge: `src/simo/merger.py`
- Gap-only column removal: `src/simo/msa.py` (`MSA.remove_gap_columns()`)

---

## Phase 1: indel simulation (structure-only)

### Purpose

Simulate insertions and deletions along the tree, producing:

1. a global append-only coordinate system (`SuperSequence S`), and
2. leaf-specific presence/absence patterns over `S`.

This phase defines the **gap pattern** of the final MSA.

### Inputs

At minimum (see `SimulationConfig` for full configuration):

- Tree topology + branch lengths
- `L0` (root length)
- Indel rates: insertion rate `λI`, deletion rate `λD`
- Indel length distribution parameters (truncated Zipf): `zipf_alpha`, `truncation`
- RNG seed (via `random_seed`)

### State and invariants

The core invariant that enables alignment reconstruction:

- For every leaf, its leaf position sequence `Li` is a **subsequence** of `S` (same order, elements unique).

SuperSequence invariants:

- **Append-only**: `S` never shrinks.
- **Uniqueness**: each position id appears at most once in `S`.
- **Root coverage**: `S` always contains every id in `0..L0-1`.

### Event semantics

Indels are simulated along each branch using a Gillespie-style competing-rates process (see `docs/mathematical_foundation.md`):

- **Insertion event**:
  - Sample an insertion length `k` from the configured length distribution.
  - Allocate `k` fresh position ids by incrementing a global counter (`max_position`).
  - Insert those ids into:
    - the current branch’s evolving sequence, and
    - the global `SuperSequence S` at the corresponding relative location.
- **Deletion event**:
  - Sample a deletion length `k`.
  - Remove `k` position ids from the current branch’s evolving sequence.
  - Do **not** remove anything from `S`.

### Output of phase 1

At the end of tree traversal:

- `S` is finalized (length `|S|`).
- Each leaf has a final position-id sequence `Li`.
- An aligned, per-leaf representation over `S` is constructed:
  - Numeric alignment (position ids or gaps) may be produced for debugging/inspection.
  - The three-phase workflow consumes the **indel mask MSA** `Mi` over `{X,-}`:
    - `Mi[p] = 'X'` if position id `S[p]` is present in `Li`, else `'-'`.

Note: `X` does **not** distinguish ancestral vs inserted sites; it only encodes presence/absence.

---

## Phase 2: substitution simulation (letters-only)

### Purpose

Simulate substitutions along the tree via a CTMC model to produce realistic letters, independent of indels.

### Key design choice (approximation)

Substitutions are evolved over the full coordinate length `|S|` as if **every position existed for the full branch time**.
There are no explicit insertion times in three-phase; gaps are applied later as a mask.

This is a deliberate approximation to a fully unified continuous-time S/I/D process (see `validation/2026-02-23_validation_three_phase_vs_alisim.md`).

### Inputs

- Tree topology + branch lengths (same as phase 1; typically re-parsed or copied)
- Alphabet and substitution model:
  - `sequence_type="dna"` with `substitution_model="jc"` (JC69)
  - `sequence_type="protein"` with `substitution_model="jtt"` (JTT)
- Substitution algorithm:
  - matrix-based (`P(t)=exp(Qt)`) or
  - Gillespie CTMC sampler
- Substitution rate scalar `μ` and optional gamma rate variation settings
- Alignment coordinate length `|S|`

Implementation note: in the reference implementation, phase 2 evolves on a **fresh copy** of the input tree
(topology + branch lengths) rather than reusing the phase-1 tree whose node objects now carry indel-evolved sequences.

### Root generation

Generate a root state of length `|S|` by sampling each site i.i.d. from the model’s equilibrium frequencies.

### Evolution

Evolve the root state down the tree according to the configured CTMC and algorithm, producing for each leaf a letter string `Ai`
of length `|S|`.

Phase 2 does not consume the per-leaf indel masks except to determine `|S|` (alignment length).

---

## Phase 3: merge (masking + post-processing)

### Purpose

Combine:

- `Mi` (gap pattern from indels) and
- `Ai` (letters from substitutions)

into the final aligned sequences `Ci`.

### Merge rule (per leaf, per column)

For each leaf `i` and each coordinate position `p` in `0..|S|-1`:

- If `Mi[p] == '-'`, then `Ci[p] = '-'`.
- If `Mi[p] == 'X'`, then `Ci[p] = Ai[p]`.

This treats indels as a **mask** applied to substitution-evolved characters.

### Validation and gap-only column removal

After merge:

- Validate merged sequences:
  - all leaves have equal length,
  - characters are in the expected alphabet plus `-`.
- Remove **gap-only columns** (columns where all leaves have `-`), yielding the final output MSA.

---

## Root sequence output (`--save-root`)

When `save_root` is enabled, the three-phase workflow additionally defines a “true phylogenetic root” output:

- The substitution phase generates a root state of length `|S|` (including insertion-created positions).
- The saved “true phylogenetic root” is the unaligned ancestral sequence of length `L0` consisting only of the original
  root sites `0..L0-1`, in their original order, with no gaps.

This is extracted by selecting from the substitution root state the indices corresponding to those original position ids.

---

## Determinism and reproducibility contract

For a fixed `SimulationConfig.random_seed` and identical configuration inputs, three-phase results are expected to be deterministic
(byte-identical FASTA output), including:

- indel patterns (phase 1),
- substitution letters (phase 2),
- merged alignment and gap-only column removal (phase 3).

For validation runs, record version metadata and seeds as described in `validation/2026-02-23_validation_three_phase_vs_alisim.md`.

---

## Always-true invariants (must hold for every run)

These are correctness properties of the three-phase workflow:

1. `SuperSequence` is append-only and contains unique position ids.
2. Every leaf’s position sequence is a subsequence of `SuperSequence`.
3. All `Mi`, `Ai`, and merged `Ci` have identical length `|S|` (before gap-only column removal).
4. Gap-only column removal preserves equal lengths across leaves.
5. Final merged characters are valid for the configured `sequence_type` plus `-`.

---

## Worked example (diagram)

`docs/simulator_tree_example.svg` illustrates:

- Phase 1 producing an indel-derived gap pattern over an alignment coordinate system,
- Phase 2 evolving letters along the same tree over the full coordinate length, and
- Phase 3 masking letters with the indel gaps to produce the final MSA.
