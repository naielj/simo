#!/usr/bin/env python3
"""Indel-only validation harness for SIMO's Gillespie indel machinery.

Validates insertion/deletion correctness independently of substitutions using
hard invariants, ordering checks, and statistical gap-pattern characterization
across a grid of regimes, trees, and root lengths.

Covers:
  - Section 5.1: Indel regime grid (symmetric, asymmetric, zero-rate)
  - Section 5.2: Root-length sensitivity
  - Section 5.3: Invariant checks (structural, ordering, statistical)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import platform
import struct
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Ensure the project source tree is importable when running as a script
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from simo.config import SimulationConfig  # noqa: E402
from simo.evolve import SequenceEvolver  # noqa: E402
from simo.msa import MSA  # noqa: E402
from simo.phases.indel_phase import IndelPhase  # noqa: E402
from simo.sequence import Sequence, SuperSequence  # noqa: E402
from simo.tree import Node, Tree, tree_from_newick_format  # noqa: E402

logger = logging.getLogger(__name__)

# ===================================================================== #
#  Constants                                                             #
# ===================================================================== #

TIER_REPLICATES: dict[str, int] = {
    "smoke": 200,
    "rigorous": 1_000,
    "publication": 5_000,
}

INDEL_REGIMES: dict[str, dict[str, float | int]] = {
    "I0": {"ins_rate": 0.0, "del_rate": 0.0, "zipf_alpha": 1.7, "truncation": 10},
    "I1": {"ins_rate": 0.05, "del_rate": 0.05, "zipf_alpha": 1.7, "truncation": 10},
    "I2": {"ins_rate": 0.2, "del_rate": 0.2, "zipf_alpha": 1.7, "truncation": 10},
    "I3": {"ins_rate": 0.5, "del_rate": 0.5, "zipf_alpha": 1.7, "truncation": 10},
    "I4": {"ins_rate": 0.2, "del_rate": 0.05, "zipf_alpha": 1.7, "truncation": 10},
    "I5": {"ins_rate": 0.05, "del_rate": 0.2, "zipf_alpha": 1.7, "truncation": 10},
}

# Robustness variants applied to I1-I5 (I0 excluded -- zero rates)
ROBUSTNESS_OVERRIDES: list[dict[str, float | int]] = [
    {"zipf_alpha": 2.0, "truncation": 10},
    {"zipf_alpha": 1.7, "truncation": 50},
]

DIFFERENTIAL_REPLICATES: int = 100

TREES: dict[str, str] = {
    "T1": "(A:0.5,B:0.5);",
    "T2": "((A:0.2,B:0.2):0.2,(C:0.2,D:0.2):0.2);",
    "T3": "(A:0.1,(B:0.1,(C:0.1,(D:0.1,(E:0.1,F:0.1):0.1):0.1):0.1):0.1);",
    "T4": "((A:0.05,B:0.2):0.5,(C:1.0,D:0.1):0.05);",
}

ROOT_LENGTHS_SMOKE: list[int] = [20, 100]
ROOT_LENGTHS_RIGOROUS: list[int] = [20, 100, 200, 1000]

MAX_SIMS_WITHOUT_CONFIRM: int = 500_000


# ===================================================================== #
#  Welford online accumulator                                            #
# ===================================================================== #

class WelfordAccumulator:
    """Online mean/variance/min/max accumulator using Welford's algorithm.

    Avoids storing all values; suitable for streaming large replicate counts.
    """

    def __init__(self) -> None:
        self.n: int = 0
        self.mean: float = 0.0
        self._m2: float = 0.0
        self.min_val: float = float("inf")
        self.max_val: float = float("-inf")

    def update(self, value: float) -> None:
        """Add a single observation."""
        self.n += 1
        delta = value - self.mean
        self.mean += delta / self.n
        delta2 = value - self.mean
        self._m2 += delta * delta2
        if value < self.min_val:
            self.min_val = value
        if value > self.max_val:
            self.max_val = value

    @property
    def variance(self) -> float:
        """Population variance (n denominator)."""
        if self.n < 2:
            return 0.0
        return self._m2 / self.n

    @property
    def std(self) -> float:
        """Population standard deviation."""
        return math.sqrt(self.variance)

    def finalize(self) -> dict[str, float]:
        """Return summary dict."""
        if self.n == 0:
            return {"mean": float("nan"), "std": float("nan"),
                    "min": float("nan"), "max": float("nan"), "n": 0}
        return {
            "mean": self.mean,
            "std": self.std,
            "min": self.min_val,
            "max": self.max_val,
            "n": self.n,
        }


def _compute_quantiles(
    sorted_values: list[float],
    quantiles: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95),
) -> dict[str, float]:
    """Compute quantiles via linear interpolation on a pre-sorted list.

    Args:
        sorted_values: Values in ascending order.
        quantiles: Probability points to compute (each in [0, 1]).

    Returns:
        Dict keyed by "p5", "p25", etc. with interpolated values.
        All NaN for empty input.
    """
    labels = {0.05: "p5", 0.25: "p25", 0.50: "p50", 0.75: "p75", 0.95: "p95"}
    n = len(sorted_values)
    if n == 0:
        return {labels.get(q, f"p{int(q * 100)}"): float("nan") for q in quantiles}

    result: dict[str, float] = {}
    for q in quantiles:
        label = labels.get(q, f"p{int(q * 100)}")
        # Linear interpolation (NumPy "linear" / "inclusive" method)
        pos = q * (n - 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        result[label] = sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])
    return result


class DistributionAccumulator:
    """Accumulator that retains individual values for distributional analysis.

    Delegates running mean/std/min/max to WelfordAccumulator and additionally
    stores all observed values for quantile computation at finalization.
    """

    def __init__(self) -> None:
        self._welford = WelfordAccumulator()
        self._values: list[float] = []

    def update(self, value: float) -> None:
        """Add a single observation."""
        self._welford.update(value)
        self._values.append(value)

    @property
    def mean(self) -> float:
        """Current running mean."""
        return self._welford.mean

    @property
    def n(self) -> int:
        """Number of observations."""
        return self._welford.n

    def finalize(self) -> dict[str, Any]:
        """Return Welford summary dict plus a quantiles sub-dict."""
        result: dict[str, Any] = dict(self._welford.finalize())
        self._values.sort()
        result["quantiles"] = _compute_quantiles(self._values)
        return result


# ===================================================================== #
#  Per-condition RNG                                                     #
# ===================================================================== #

def make_condition_rng(
    base_seed: int,
    regime: str,
    tree_name: str,
    root_length: int,
) -> np.random.Generator:
    """Create a deterministic, independent RNG stream for one condition.

    SHA256-hashes the condition tag into 8 uint32 words used as SeedSequence
    entropy, so every (regime, tree, root_length) combination gets its own
    non-overlapping stream.

    Args:
        base_seed: Global seed from CLI.
        regime: Regime name (e.g. "I2" or "I2_rob0").
        tree_name: Tree identifier (e.g. "T1").
        root_length: Root sequence length.

    Returns:
        numpy Generator seeded deterministically for this condition.
    """
    tag = f"{base_seed}:{regime}:{tree_name}:{root_length}"
    digest = hashlib.sha256(tag.encode()).digest()
    entropy = list(struct.unpack("<8I", digest))
    return np.random.default_rng(np.random.SeedSequence(entropy))


# ===================================================================== #
#  Config and tree helpers                                               #
# ===================================================================== #

def _make_config(
    tree_str: str,
    root_length: int,
    ins_rate: float,
    del_rate: float,
    zipf_alpha: float,
    truncation: int,
    seed: int,
) -> SimulationConfig:
    """Build a SimulationConfig for indel-only simulation."""
    return SimulationConfig(
        tree=tree_str,
        root_length=root_length,
        insertion_rate=ins_rate,
        deletion_rate=del_rate,
        zipf_alpha=zipf_alpha,
        truncation=truncation,
        random_seed=seed,
        sequence_type="string",
        enable_substitutions=False,
    )


def get_root_lengths(tier: str) -> list[int]:
    """Return root lengths for the given tier."""
    if tier == "smoke":
        return ROOT_LENGTHS_SMOKE
    return ROOT_LENGTHS_RIGOROUS


def _deep_copy_node(node: Node) -> Node:
    """Create a deep copy of a tree node and its children."""
    new_node = Node(node.name)
    new_node.distance_to_parent = node.distance_to_parent
    for child in node.children:
        new_child = _deep_copy_node(child)
        new_node.add_child(new_child, child.distance_to_parent)
    return new_node


def _copy_tree(tree: Tree) -> Tree:
    """Deep-copy a Tree (mirrors Simulator._create_simulation_tree)."""
    if tree.root is None:
        raise ValueError("Cannot copy a tree with no root")
    return Tree(_deep_copy_node(tree.root))


# ===================================================================== #
#  Simulation runner (manual pipeline)                                   #
# ===================================================================== #

def run_single_simulation(
    base_tree: Tree,
    root_length: int,
    ins_rate: float,
    del_rate: float,
    zipf_alpha: float,
    truncation: int,
    seed: int,
) -> dict[str, Any]:
    """Run one indel-only simulation using Simulator internals.

    Mirrors the production init path (tree copy, SuperSequence, evolver) but
    calls IndelPhase directly to capture pre-removal state.

    Returns:
        Dict with super_sequence, leaf_sequences, alignment_dict, msa,
        and pre/post removal metrics.
    """
    config = _make_config(
        base_tree.to_newick() if hasattr(base_tree, "to_newick") else "(A:1);",
        root_length, ins_rate, del_rate, zipf_alpha, truncation, seed,
    )
    # Force uint32 to avoid position overflow on short roots with high ins_rate.
    # The production config uses root_length*10 to pick dtype, which underestimates
    # growth for aggressive indel regimes tested here.
    config.dtype = np.uint32

    # Init simulation state (mirrors Simulator._init_simulation_state)
    tree = _copy_tree(base_tree)
    super_sequence = SuperSequence.create_numeric(root_length, dtype=config.dtype)
    tree.root.sequence = super_sequence.copy()
    rng = np.random.default_rng(seed=seed)
    evolver = SequenceEvolver(config, rng)
    evolver.max_position = root_length - 1

    # Run indel phase.  evolve_branch() raises ValueError on fully-deleted
    # sequences (a known limitation).  Catch it and return a "fully deleted"
    # sentinel so the harness can accumulate the edge-case metric without
    # aborting the entire run.
    indel_phase = IndelPhase()
    try:
        indel_phase.simulate_tree(tree, super_sequence, evolver)
    except ValueError as exc:
        if "Cannot evolve empty sequence" in str(exc):
            logger.debug("Fully deleted sequence encountered (seed=%d)", seed)
            return _empty_simulation_result(super_sequence, root_length)
        raise

    # Capture leaf sequences before alignment generation
    leaf_sequences = _collect_leaf_sequences(tree)

    # Generate alignment dict (pre gap-column removal).
    # IMPORTANT: MSA.from_dict stores a direct reference -- remove_gap_columns
    # will mutate the dict in place. Extract pre-removal metrics first.
    alignment_dict = indel_phase.generate_alignment_dict(tree, super_sequence)
    pre_metrics = extract_pre_removal_metrics(alignment_dict, root_length)

    # Snapshot alignment lengths for invariant checking before gap removal
    # (remove_gap_columns mutates the dict via MSA's direct reference)
    pre_removal_alignment_dict = {
        name: list(row) for name, row in alignment_dict.items()
    }

    # Create MSA and remove gap columns
    if alignment_dict:
        msa = MSA.from_dict(alignment_dict, "string")
        msa.remove_gap_columns()
    else:
        msa = None

    post_metrics = extract_post_removal_metrics(msa, root_length)

    return {
        "super_sequence": super_sequence,
        "leaf_sequences": leaf_sequences,
        "alignment_dict": pre_removal_alignment_dict,
        "msa": msa,
        "pre_removal_metrics": pre_metrics,
        "post_removal_metrics": post_metrics,
        "empty_sequence_error": False,
    }


def _empty_simulation_result(
    super_sequence: SuperSequence,
    root_length: int,  # noqa: ARG001 -- kept for call-site clarity
) -> dict[str, Any]:
    """Return a sentinel result for simulations aborted by fully-deleted sequences."""
    return {
        "super_sequence": super_sequence,
        "leaf_sequences": {},
        "alignment_dict": {},
        "msa": None,
        "pre_removal_metrics": {"pre_removal_alignment_length": len(super_sequence)},
        "post_removal_metrics": {
            "alignment_length": 0,
            "gap_fraction": 1.0,
            "ungapped_length": 0.0,
            "gap_block_count": 0.0,
            "gap_block_lengths": [],
            "fraction_fully_deleted": 1.0,
            "leaf_gap_fractions": [],
            "leaf_ungapped_lengths": [],
            "leaf_gap_block_counts": [],
        },
        "empty_sequence_error": True,
    }


def _collect_leaf_sequences(tree: Tree) -> dict[str, Sequence]:
    """Collect leaf Sequence objects from a tree."""
    leaves: dict[str, Sequence] = {}

    def _rec(node: Node) -> None:
        if not node.children:
            assert isinstance(node.sequence, Sequence)
            leaves[node.name] = node.sequence
        for child in node.children:
            _rec(child)

    if tree.root is not None:
        _rec(tree.root)
    return leaves


# ===================================================================== #
#  Metric extraction                                                     #
# ===================================================================== #

def extract_pre_removal_metrics(
    alignment_dict: dict[str, list[str]],
    root_length: int,  # noqa: ARG001 -- kept for API symmetry
) -> dict[str, Any]:
    """Extract metrics from pre-gap-removal alignment dict.

    Args:
        alignment_dict: Leaf name -> list of characters (str or "-").
        root_length: Original root sequence length.

    Returns:
        Dict with pre_removal_alignment_length.
    """
    if not alignment_dict:
        return {"pre_removal_alignment_length": 0}
    first_seq = next(iter(alignment_dict.values()))
    return {"pre_removal_alignment_length": len(first_seq)}


def extract_post_removal_metrics(
    msa: MSA | None,
    root_length: int,  # noqa: ARG001 -- kept for API symmetry
) -> dict[str, Any]:
    """Extract metrics from post-gap-removal MSA.

    Returns per-leaf gap metrics averaged across leaves, plus alignment_length.
    """
    if msa is None or not msa.alignments:
        return {
            "alignment_length": 0,
            "gap_fraction": 1.0,
            "ungapped_length": 0.0,
            "gap_block_count": 0.0,
            "gap_block_lengths": [],
            "fraction_fully_deleted": 1.0,
            "leaf_gap_fractions": [],
            "leaf_ungapped_lengths": [],
            "leaf_gap_block_counts": [],
        }

    first_seq = next(iter(msa.alignments.values()))
    alignment_length = len(first_seq)

    if alignment_length == 0:
        return {
            "alignment_length": 0,
            "gap_fraction": 1.0,
            "ungapped_length": 0.0,
            "gap_block_count": 0.0,
            "gap_block_lengths": [],
            "fraction_fully_deleted": 1.0,
            "leaf_gap_fractions": [],
            "leaf_ungapped_lengths": [],
            "leaf_gap_block_counts": [],
        }

    # Per-leaf metrics
    leaf_gap_fractions = []
    leaf_ungapped_lengths = []
    leaf_gap_block_counts = []
    all_gap_block_lengths = []
    n_fully_deleted = 0

    for seq in msa.alignments.values():
        metrics = _leaf_gap_metrics(seq)
        leaf_gap_fractions.append(metrics["gap_fraction"])
        leaf_ungapped_lengths.append(metrics["ungapped_length"])
        leaf_gap_block_counts.append(metrics["gap_block_count"])
        all_gap_block_lengths.extend(metrics["gap_block_lengths"])
        if metrics["ungapped_length"] == 0:
            n_fully_deleted += 1

    n_leaves = len(msa.alignments)
    return {
        "alignment_length": alignment_length,
        "gap_fraction": sum(leaf_gap_fractions) / n_leaves,
        "ungapped_length": sum(leaf_ungapped_lengths) / n_leaves,
        "gap_block_count": sum(leaf_gap_block_counts) / n_leaves,
        "gap_block_lengths": all_gap_block_lengths,
        "fraction_fully_deleted": n_fully_deleted / n_leaves,
        "leaf_gap_fractions": leaf_gap_fractions,
        "leaf_ungapped_lengths": leaf_ungapped_lengths,
        "leaf_gap_block_counts": leaf_gap_block_counts,
    }


def _leaf_gap_metrics(sequence: list[str]) -> dict[str, Any]:
    """Compute gap metrics for a single leaf alignment row.

    Args:
        sequence: List of characters where "-" indicates a gap.

    Returns:
        Dict with ungapped_length, gap_fraction, gap_block_count,
        gap_block_lengths.
    """
    total = len(sequence)
    if total == 0:
        return {
            "ungapped_length": 0,
            "gap_fraction": 1.0,
            "gap_block_count": 0,
            "gap_block_lengths": [],
        }

    gap_count = 0
    gap_block_lengths: list[int] = []
    current_block = 0

    for char in sequence:
        if char == "-":
            gap_count += 1
            current_block += 1
        else:
            if current_block > 0:
                gap_block_lengths.append(current_block)
                current_block = 0
    # Close trailing gap block
    if current_block > 0:
        gap_block_lengths.append(current_block)

    ungapped_length = total - gap_count
    gap_fraction = gap_count / total

    return {
        "ungapped_length": ungapped_length,
        "gap_fraction": gap_fraction,
        "gap_block_count": len(gap_block_lengths),
        "gap_block_lengths": gap_block_lengths,
    }


# ===================================================================== #
#  Invariant checks                                                      #
# ===================================================================== #

def check_supersequence_invariants(
    super_seq: SuperSequence,
    root_length: int,
) -> dict[str, Any]:
    """Tier 1: SuperSequence structural integrity.

    Checks:
      - len(super_sequence) >= root_length
      - All root positions [0, root_length) present
      - Position IDs unique
      - position_map consistent with data
    """
    errors: list[str] = []

    if len(super_seq) < root_length:
        errors.append(
            f"super_sequence length {len(super_seq)} < root_length {root_length}"
        )

    # Check root positions present
    for pos in range(root_length):
        if pos not in super_seq.position_map:
            errors.append(f"root position {pos} missing from position_map")
            break  # Avoid flooding with errors

    # Unique positions (implicit in SuperSequence constructor, but verify)
    if len(super_seq.position_map) != len(super_seq):
        errors.append(
            f"position_map size {len(super_seq.position_map)} != "
            f"data size {len(super_seq)}"
        )

    # Consistency check
    try:
        super_seq.validate_consistency()
    except ValueError as e:
        errors.append(f"consistency check failed: {e}")

    return {"passed": len(errors) == 0, "errors": errors}


def check_leaf_subsequence(
    super_seq: SuperSequence,
    leaf_sequences: dict[str, Sequence],
) -> dict[str, Any]:
    """Tier 1: Every leaf's positions are a monotonic subset of SuperSequence.

    Each leaf's position list must be a subset of the SuperSequence and appear
    in monotonically increasing index order within the SuperSequence.
    """
    errors: list[str] = []

    for name, leaf_seq in leaf_sequences.items():
        # Check subset
        prev_idx = -1
        for i, pos in enumerate(leaf_seq.data):
            if pos not in super_seq.position_map:
                errors.append(
                    f"leaf {name}: position {pos} not in super_sequence"
                )
                break
            idx = super_seq.get_index(pos)
            if idx <= prev_idx:
                errors.append(
                    f"leaf {name}: non-monotonic at position {i}: "
                    f"get_index({pos})={idx} <= prev {prev_idx}"
                )
                break
            prev_idx = idx

    return {"passed": len(errors) == 0, "errors": errors}


def check_alignment_consistency(
    alignment_dict: dict[str, list[str]],
    super_seq_length: int,
) -> dict[str, Any]:
    """Tier 1: All rows in pre-removal alignment have length == len(super_sequence)."""
    errors: list[str] = []

    for name, row in alignment_dict.items():
        if len(row) != super_seq_length:
            errors.append(
                f"leaf {name}: alignment row length {len(row)} != "
                f"super_seq_length {super_seq_length}"
            )

    return {"passed": len(errors) == 0, "errors": errors}


def check_coordinate_invariants(
    super_seq: SuperSequence,
    leaf_sequences: dict[str, Sequence],
    root_length: int,
) -> dict[str, Any]:
    """Tier 1: Global coordinate system integrity.

    Complements check_supersequence_invariants() which validates SuperSequence
    structure (length, uniqueness, position_map consistency) but breaks on first
    missing root position.  This function adds:
      1. No duplicate position IDs within any single leaf.
      2. All leaf position IDs fall within [0, max_position].
      3. Every root position [0, root_length) is present in SuperSequence
         (exhaustive -- reports up to 10 missing positions for debugging).
    """
    errors: list[str] = []

    # Root coverage (exhaustive)
    missing_root_positions = [
        pos for pos in range(root_length) if pos not in super_seq.position_map
    ]
    if missing_root_positions:
        errors.append(
            f"root positions missing from super_sequence: "
            f"{missing_root_positions[:10]}"
            f"{' ...' if len(missing_root_positions) > 10 else ''}"
        )

    max_pos = super_seq.max_position

    for name, leaf_seq in leaf_sequences.items():
        # Duplicate check within leaf
        seen: set[int] = set()
        for pos_id in leaf_seq.data:
            if pos_id in seen:
                errors.append(f"leaf {name}: duplicate position ID {pos_id}")
                break
            seen.add(pos_id)

        # Range validity
        for pos_id in leaf_seq.data:
            if pos_id < 0 or pos_id > max_pos:
                errors.append(
                    f"leaf {name}: position ID {pos_id} outside "
                    f"[0, {max_pos}]"
                )
                break

    return {"passed": len(errors) == 0, "errors": errors}


def check_zero_gap(
    msa: MSA | None,
    root_length: int,
) -> dict[str, Any]:
    """Tier 1: For I0 (zero rates), no gaps and all leaves have ungapped_length == root_length."""
    errors: list[str] = []

    if msa is None or not msa.alignments:
        errors.append("MSA is empty for I0 regime")
        return {"passed": False, "errors": errors}

    for name, seq in msa.alignments.items():
        gap_count = sum(1 for c in seq if c == "-")
        if gap_count > 0:
            errors.append(f"leaf {name}: {gap_count} gap characters in I0 regime")

        ungapped = len(seq) - gap_count
        if ungapped != root_length:
            errors.append(
                f"leaf {name}: ungapped length {ungapped} != root_length {root_length}"
            )

    return {"passed": len(errors) == 0, "errors": errors}


def check_determinism(
    tree_str: str,
    root_length: int,
    ins_rate: float,
    del_rate: float,
    zipf_alpha: float,
    truncation: int,
    seed: int,
) -> dict[str, Any]:
    """Tier 1: Two fresh Simulators with identical seed produce identical MSA output."""
    from simo.simulator import Simulator

    config1 = _make_config(
        tree_str, root_length, ins_rate, del_rate, zipf_alpha, truncation, seed,
    )
    config2 = _make_config(
        tree_str, root_length, ins_rate, del_rate, zipf_alpha, truncation, seed,
    )

    sim1 = Simulator(config1)
    msa1 = sim1.run_simulation()

    sim2 = Simulator(config2)
    msa2 = sim2.run_simulation()

    # Compare MSA alignments
    if set(msa1.alignments.keys()) != set(msa2.alignments.keys()):
        return {
            "passed": False,
            "error": "leaf name sets differ",
        }

    for name in msa1.alignments:
        if msa1.alignments[name] != msa2.alignments[name]:
            return {
                "passed": False,
                "error": f"leaf {name} sequences differ",
            }

    return {"passed": True}


# ===================================================================== #
#  Ordering invariant checks                                             #
# ===================================================================== #

def check_ordering_invariants(
    condition_summaries: dict[str, dict[str, Any]],
    min_root_length: int = 100,
) -> list[dict[str, Any]]:
    """Tier 2: Post-hoc directional checks on accumulated means.

    Only applies to conditions where root_length >= min_root_length.
    Uses the mean gap_fraction, ungapped_length, alignment_length from
    condition summaries keyed by (regime, tree_name, root_length).

    Returns:
        List of ordering check result dicts.
    """
    results: list[dict[str, Any]] = []

    # Group by (tree_name, root_length) for cross-regime comparisons
    groups: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    for summary in condition_summaries.values():
        regime = summary.get("regime", "")
        tree_name = summary.get("tree_name", "")
        rl = summary.get("root_length", 0)
        if rl < min_root_length:
            continue
        group_key = (tree_name, rl)
        if group_key not in groups:
            groups[group_key] = {}
        groups[group_key][regime] = summary

    for (tree_name, rl), regimes in sorted(groups.items()):
        # gap_fraction(I2) > gap_fraction(I1)
        if "I1" in regimes and "I2" in regimes:
            gf_i1 = regimes["I1"]["metrics"]["gap_fraction"]["mean"]
            gf_i2 = regimes["I2"]["metrics"]["gap_fraction"]["mean"]
            passed = gf_i2 > gf_i1
            results.append({
                "check": "gap_fraction(I2) > gap_fraction(I1)",
                "tree": tree_name, "root_length": rl,
                "passed": passed,
                "gap_fraction_I1": gf_i1, "gap_fraction_I2": gf_i2,
            })

        # gap_fraction(I3) > gap_fraction(I2)
        if "I2" in regimes and "I3" in regimes:
            gf_i2 = regimes["I2"]["metrics"]["gap_fraction"]["mean"]
            gf_i3 = regimes["I3"]["metrics"]["gap_fraction"]["mean"]
            passed = gf_i3 > gf_i2
            results.append({
                "check": "gap_fraction(I3) > gap_fraction(I2)",
                "tree": tree_name, "root_length": rl,
                "passed": passed,
                "gap_fraction_I2": gf_i2, "gap_fraction_I3": gf_i3,
            })

        # ungapped_length(I5) < ungapped_length(I4) (I5 is del-heavy)
        if "I4" in regimes and "I5" in regimes:
            ul_i4 = regimes["I4"]["metrics"]["ungapped_length"]["mean"]
            ul_i5 = regimes["I5"]["metrics"]["ungapped_length"]["mean"]
            passed = ul_i5 < ul_i4
            results.append({
                "check": "ungapped_length(I5) < ungapped_length(I4)",
                "tree": tree_name, "root_length": rl,
                "passed": passed,
                "ungapped_length_I4": ul_i4, "ungapped_length_I5": ul_i5,
            })

        # alignment_length(I4) > alignment_length(I5) (I4 is ins-heavy)
        if "I4" in regimes and "I5" in regimes:
            al_i4 = regimes["I4"]["metrics"]["alignment_length"]["mean"]
            al_i5 = regimes["I5"]["metrics"]["alignment_length"]["mean"]
            passed = al_i4 > al_i5
            results.append({
                "check": "alignment_length(I4) > alignment_length(I5)",
                "tree": tree_name, "root_length": rl,
                "passed": passed,
                "alignment_length_I4": al_i4, "alignment_length_I5": al_i5,
            })

    return results


# ===================================================================== #
#  Tiny-tree differential check                                          #
# ===================================================================== #

def _reconstruct_alignment_row(
    leaf_seq: Sequence,
    super_seq: SuperSequence,
) -> list[str]:
    """Reconstruct a single alignment row from first principles.

    Walks each column of the SuperSequence. If the column's position ID is
    present in the leaf, emit the position ID as a string; otherwise emit "-".

    This is intentionally naive (O(L * S) with a set lookup per column) to
    serve as an independent reference for IndelPhase._align_small_tree.
    """
    leaf_ids = set(leaf_seq.data)
    row: list[str] = []
    for pos_id in super_seq.data:
        if pos_id in leaf_ids:
            row.append(str(pos_id))
        else:
            row.append("-")
    return row


def check_tiny_tree_differential(
    base_seed: int,
    n_replicates: int = DIFFERENTIAL_REPLICATES,
) -> dict[str, Any]:
    """Tier 1: Reconstruct MSA from SuperSequence on tiny inputs and compare.

    Runs T1 with root_length in {5, 10} across regimes I1-I5. For each
    replicate, independently rebuilds the alignment from the SuperSequence
    and leaf Sequences, then compares to IndelPhase.generate_alignment_dict().

    Returns:
        Dict with passed flag, total comparisons, and any mismatch details.
    """
    errors: list[str] = []
    total_comparisons = 0

    tree_str = TREES["T1"]
    base_tree = tree_from_newick_format(tree_str)
    regimes = ["I1", "I2", "I3", "I4", "I5"]
    root_lengths = [5, 10]

    for regime_name in regimes:
        params = INDEL_REGIMES[regime_name]
        for rl in root_lengths:
            cond_rng = make_condition_rng(
                base_seed, f"diff_{regime_name}", "T1", rl,
            )

            for rep_idx in range(n_replicates):
                rep_seed = int(cond_rng.integers(0, 2**31))
                sim_result = run_single_simulation(
                    base_tree, rl,
                    params["ins_rate"], params["del_rate"],
                    params["zipf_alpha"], int(params["truncation"]),
                    rep_seed,
                )

                if sim_result.get("empty_sequence_error", False):
                    continue

                super_seq = sim_result["super_sequence"]
                leaf_seqs = sim_result["leaf_sequences"]
                alignment_dict = sim_result["alignment_dict"]

                # Independently reconstruct and compare
                for leaf_name, leaf_seq in leaf_seqs.items():
                    total_comparisons += 1
                    reconstructed = _reconstruct_alignment_row(
                        leaf_seq, super_seq,
                    )
                    production = alignment_dict.get(leaf_name, [])

                    if reconstructed != production:
                        errors.append(
                            f"{regime_name}/rl={rl}/rep={rep_idx}/"
                            f"leaf={leaf_name}: mismatch at seed={rep_seed}"
                        )
                        # Cap error output
                        if len(errors) >= 10:
                            errors.append("... (capped at 10 mismatches)")
                            return {
                                "passed": False,
                                "errors": errors,
                                "total_comparisons": total_comparisons,
                            }

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "total_comparisons": total_comparisons,
    }


# ===================================================================== #
#  Metadata and I/O                                                      #
# ===================================================================== #

def _git_sha() -> str:
    """Return the current SIMO git commit SHA, or 'unknown' on failure."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
            cwd=_PROJECT_ROOT,
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def _uv_lock_hash() -> str:
    """Return SHA-256 hex digest of uv.lock, or 'not found'."""
    lock_path = _PROJECT_ROOT / "uv.lock"
    if not lock_path.exists():
        return "not found"
    return hashlib.sha256(lock_path.read_bytes()).hexdigest()


def collect_metadata(args: argparse.Namespace, n_conditions: int) -> dict[str, Any]:
    """Build a metadata header dict from CLI args and environment."""
    return {
        "type": "metadata",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "simo_git_sha": _git_sha(),
        "uv_lock_sha256": _uv_lock_hash(),
        "tier": args.tier,
        "replicates": TIER_REPLICATES[args.tier],
        "seed": args.seed,
        "regimes": args.regimes,
        "trees": args.trees,
        "root_lengths": get_root_lengths(args.tier),
        "n_conditions": n_conditions,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
    }


def write_jsonl(path: Path, row: dict[str, Any]) -> None:
    """Append a single JSON object as one line to a JSONL file.

    Opens and closes per row for crash safety on long HPC runs.
    """
    with open(path, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")


def _format_pass_fail(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


# ===================================================================== #
#  Summary printer                                                       #
# ===================================================================== #

def print_summary(
    condition_results: list[dict[str, Any]],
    ordering_results: list[dict[str, Any]],
    differential_result: dict[str, Any] | None,
    tier: str,
    R: int,
) -> None:
    """Print a compact summary of all validation results."""
    # Section 1: Invariant check matrix
    print(f"\n{'=' * 60}")
    print(f"  Indel Validation Results -- tier={tier}, R={R:,}")
    print(f"{'=' * 60}")

    inv_pass = sum(1 for r in condition_results if r.get("invariants_passed", False))
    inv_total = len(condition_results)
    print(f"\n--- Invariant checks: {inv_pass}/{inv_total} conditions passed ---\n")

    # Compact table: regime | tree | root_len | invariants | gap_frac | ungap_len | aln_len
    header = (
        f"{'Regime':<12} {'Tree':<6} {'RootL':>6} {'Inv':>5} "
        f"{'GapFrac':>10} {'UngapLen':>10} {'AlnLen':>10}"
    )
    print(header)
    print("-" * len(header))

    for r in condition_results:
        inv_tag = _format_pass_fail(r.get("invariants_passed", False))
        metrics = r.get("metrics", {})
        gf = metrics.get("gap_fraction", {})
        ul = metrics.get("ungapped_length", {})
        al = metrics.get("alignment_length", {})

        gf_str = f"{gf.get('mean', float('nan')):.4f}" if gf else "N/A"
        ul_str = f"{ul.get('mean', float('nan')):.1f}" if ul else "N/A"
        al_str = f"{al.get('mean', float('nan')):.1f}" if al else "N/A"

        print(
            f"{r.get('regime', '?'):<12} {r.get('tree_name', '?'):<6} "
            f"{r.get('root_length', '?'):>6} {inv_tag:>5} "
            f"{gf_str:>10} {ul_str:>10} {al_str:>10}"
        )

    # Section 2: Ordering invariants
    if ordering_results:
        ord_pass = sum(1 for r in ordering_results if r["passed"])
        ord_total = len(ordering_results)
        print(f"\n--- Ordering invariants: {ord_pass}/{ord_total} passed ---\n")
        for r in ordering_results:
            tag = _format_pass_fail(r["passed"])
            print(f"  [{tag}] {r['check']} (tree={r['tree']}, rl={r['root_length']})")
    else:
        print("\n--- Ordering invariants: skipped ---")

    # Section 3: Differential check
    if differential_result is not None:
        tag = _format_pass_fail(differential_result["passed"])
        n_cmp = differential_result.get("total_comparisons", 0)
        print(f"\n--- Tiny-tree differential: [{tag}] ({n_cmp:,} comparisons) ---")
        if not differential_result["passed"]:
            for err in differential_result.get("errors", []):
                print(f"  {err}")
    else:
        print("\n--- Tiny-tree differential: skipped ---")

    # Overall
    all_inv_ok = all(r.get("invariants_passed", False) for r in condition_results)
    all_ord_ok = all(r["passed"] for r in ordering_results) if ordering_results else True
    diff_ok = differential_result["passed"] if differential_result else True
    overall = all_inv_ok and all_ord_ok and diff_ok
    print(f"\n{'=' * 60}")
    print(f"  Overall: {'PASS' if overall else 'FAIL'}")
    print(f"{'=' * 60}\n")


# ===================================================================== #
#  CLI                                                                   #
# ===================================================================== #

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Indel-only validation harness for SIMO.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--tier",
        choices=list(TIER_REPLICATES.keys()),
        default="smoke",
        help="Replicate tier (default: smoke, R=200)",
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=list(INDEL_REGIMES.keys()),
        help="Regime(s) to test (default: all)",
    )
    parser.add_argument(
        "--trees",
        nargs="+",
        default=list(TREES.keys()),
        help="Tree(s) to test (default: all)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Base random seed (default: 42)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("validation/results"),
        help="Directory for JSONL output (default: validation/results)",
    )
    parser.add_argument(
        "--skip-invariants", action="store_true",
        help="Skip tier-1 hard invariant checks",
    )
    parser.add_argument(
        "--skip-robustness", action="store_true",
        help="Skip robustness variants (Zipf/truncation overrides)",
    )
    parser.add_argument(
        "--skip-ordering", action="store_true",
        help="Skip tier-2 ordering invariant checks",
    )
    parser.add_argument(
        "--skip-determinism", action="store_true",
        help="Skip determinism check",
    )
    parser.add_argument(
        "--skip-differential", action="store_true",
        help="Skip tiny-tree differential alignment check",
    )
    parser.add_argument(
        "--confirm-large-run", action="store_true",
        help="Allow runs exceeding 500K total simulations",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print per-condition details",
    )
    return parser.parse_args(argv)


# ===================================================================== #
#  Condition builder                                                     #
# ===================================================================== #

def _build_conditions(
    args: argparse.Namespace,
    root_lengths: list[int],
) -> list[dict[str, Any]]:
    """Build the full condition grid from CLI args.

    Returns a list of condition dicts, each with keys:
      regime, regime_label, tree_name, tree_str, root_length,
      ins_rate, del_rate, zipf_alpha, truncation
    """
    conditions: list[dict[str, Any]] = []

    for regime_name in args.regimes:
        if regime_name not in INDEL_REGIMES:
            logger.warning("Unknown regime %s, skipping", regime_name)
            continue
        params = INDEL_REGIMES[regime_name]

        for tree_name in args.trees:
            if tree_name not in TREES:
                logger.warning("Unknown tree %s, skipping", tree_name)
                continue
            tree_str = TREES[tree_name]

            for rl in root_lengths:
                conditions.append({
                    "regime": regime_name,
                    "regime_label": regime_name,
                    "tree_name": tree_name,
                    "tree_str": tree_str,
                    "root_length": rl,
                    "ins_rate": params["ins_rate"],
                    "del_rate": params["del_rate"],
                    "zipf_alpha": params["zipf_alpha"],
                    "truncation": params["truncation"],
                })

        # Robustness variants (I1-I5 only, not I0)
        if not args.skip_robustness and regime_name != "I0":
            for rob_idx, override in enumerate(ROBUSTNESS_OVERRIDES):
                rob_label = f"{regime_name}_rob{rob_idx}"
                merged = {**params, **override}
                for tree_name in args.trees:
                    if tree_name not in TREES:
                        continue
                    tree_str = TREES[tree_name]
                    for rl in root_lengths:
                        conditions.append({
                            "regime": regime_name,
                            "regime_label": rob_label,
                            "tree_name": tree_name,
                            "tree_str": tree_str,
                            "root_length": rl,
                            "ins_rate": merged["ins_rate"],
                            "del_rate": merged["del_rate"],
                            "zipf_alpha": merged["zipf_alpha"],
                            "truncation": merged["truncation"],
                        })

    return conditions


# ===================================================================== #
#  Main orchestrator                                                     #
# ===================================================================== #

def main(argv: list[str] | None = None) -> int:
    """Run the indel-only validation suite.

    Returns:
        0 if all checks pass, 1 if any check fails.
    """
    args = parse_args(argv)

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    R = TIER_REPLICATES[args.tier]
    base_seed = args.seed
    root_lengths = get_root_lengths(args.tier)

    # Build condition grid
    conditions = _build_conditions(args, root_lengths)
    total_sims = len(conditions) * R

    logger.info(
        "Indel validation: %d conditions x %d replicates = %d total simulations",
        len(conditions), R, total_sims,
    )

    if total_sims > MAX_SIMS_WITHOUT_CONFIRM and not args.confirm_large_run:
        logger.error(
            "Total simulation count %d exceeds %d. "
            "Use --confirm-large-run to proceed.",
            total_sims, MAX_SIMS_WITHOUT_CONFIRM,
        )
        return 1

    # Output setup
    args.output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jsonl_path = args.output_dir / f"indel_{args.tier}_{timestamp}.jsonl"

    metadata = collect_metadata(args, len(conditions))
    metadata["total_simulations"] = total_sims
    write_jsonl(jsonl_path, metadata)
    logger.info("Results will be written to %s", jsonl_path)

    # Pre-parse trees
    parsed_trees: dict[str, Tree] = {}
    for tree_name in args.trees:
        if tree_name in TREES:
            parsed_trees[tree_name] = tree_from_newick_format(TREES[tree_name])

    # Track determinism checks already performed: (tree_name, root_length)
    determinism_done: set[tuple[str, int]] = set()

    # Run conditions
    all_condition_results: list[dict[str, Any]] = []
    # Keyed by (regime_label, tree_name, root_length) for ordering checks
    condition_summaries: dict[str, dict[str, Any]] = {}

    for cond_idx, cond in enumerate(conditions):
        regime_label = cond["regime_label"]
        tree_name = cond["tree_name"]
        rl = cond["root_length"]
        base_tree = parsed_trees[tree_name]

        logger.info(
            "[%d/%d] regime=%s tree=%s root_length=%d",
            cond_idx + 1, len(conditions), regime_label, tree_name, rl,
        )

        # Per-condition RNG for replicate seeds
        cond_rng = make_condition_rng(base_seed, regime_label, tree_name, rl)

        # Accumulators -- distributional accumulators retain per-leaf values
        # for quantile computation; Welford-only for per-replicate scalars.
        acc_alignment_length = WelfordAccumulator()
        acc_pre_removal_length = WelfordAccumulator()
        acc_gap_fraction = DistributionAccumulator()
        acc_ungapped_length = DistributionAccumulator()
        acc_gap_block_count = DistributionAccumulator()
        acc_gap_block_length = DistributionAccumulator()
        acc_fraction_fully_deleted = DistributionAccumulator()
        n_leaf_replicate_pairs = 0

        invariant_results: dict[str, Any] = {}

        for rep_idx in range(R):
            rep_seed = int(cond_rng.integers(0, 2**31))

            sim_result = run_single_simulation(
                base_tree, rl,
                cond["ins_rate"], cond["del_rate"],
                cond["zipf_alpha"], cond["truncation"],
                rep_seed,
            )

            # Tier 1: Hard invariants on first replicate only
            # Skip if the first replicate hit the empty-sequence edge case
            if (
                rep_idx == 0
                and not args.skip_invariants
                and not sim_result.get("empty_sequence_error", False)
            ):
                super_seq = sim_result["super_sequence"]
                leaf_seqs = sim_result["leaf_sequences"]
                alignment_dict = sim_result["alignment_dict"]
                msa = sim_result["msa"]

                inv_ss = check_supersequence_invariants(super_seq, rl)
                inv_ls = check_leaf_subsequence(super_seq, leaf_seqs)
                inv_ac = check_alignment_consistency(
                    alignment_dict, len(super_seq)
                )
                inv_coord = check_coordinate_invariants(
                    super_seq, leaf_seqs, rl,
                )
                invariant_results = {
                    "supersequence": inv_ss,
                    "leaf_subsequence": inv_ls,
                    "alignment_consistency": inv_ac,
                    "coordinate": inv_coord,
                }

                # I0 zero-gap check
                if cond["regime"] == "I0":
                    inv_zg = check_zero_gap(msa, rl)
                    invariant_results["zero_gap"] = inv_zg

                if args.verbose:
                    for check_name, check_result in invariant_results.items():
                        tag = _format_pass_fail(check_result["passed"])
                        print(f"  [{tag}] {regime_label}/{tree_name}/rl={rl} {check_name}")

            # Accumulate metrics
            pre_m = sim_result["pre_removal_metrics"]
            post_m = sim_result["post_removal_metrics"]

            acc_pre_removal_length.update(pre_m["pre_removal_alignment_length"])
            acc_alignment_length.update(post_m["alignment_length"])

            # Feed per-leaf values (not per-replicate means) for distributional metrics
            for gf in post_m["leaf_gap_fractions"]:
                acc_gap_fraction.update(gf)
            for ul in post_m["leaf_ungapped_lengths"]:
                acc_ungapped_length.update(ul)
            for bc in post_m["leaf_gap_block_counts"]:
                acc_gap_block_count.update(bc)

            # Pool gap block lengths across all leaves within this replicate
            for bl in post_m["gap_block_lengths"]:
                acc_gap_block_length.update(bl)

            # Per-replicate fraction of fully deleted leaves
            acc_fraction_fully_deleted.update(post_m["fraction_fully_deleted"])
            if sim_result["msa"] is not None:
                n_leaf_replicate_pairs += len(sim_result["msa"].alignments)

        # Determinism check (once per tree/root_length pair, on regime I2 or first available)
        det_key = (tree_name, rl)
        if (
            not args.skip_determinism
            and cond["regime"] == "I2"
            and regime_label == "I2"  # Only base regime, not robustness
            and det_key not in determinism_done
        ):
            det_seed = int(cond_rng.integers(0, 2**31))
            det_result = check_determinism(
                cond["tree_str"], rl,
                cond["ins_rate"], cond["del_rate"],
                cond["zipf_alpha"], cond["truncation"],
                det_seed,
            )
            invariant_results["determinism"] = det_result
            determinism_done.add(det_key)

            if args.verbose:
                tag = _format_pass_fail(det_result["passed"])
                print(f"  [{tag}] determinism tree={tree_name} rl={rl}")

        # Finalize metrics
        ffd_summary = acc_fraction_fully_deleted.finalize()
        metrics = {
            "alignment_length": acc_alignment_length.finalize(),
            "pre_removal_alignment_length": acc_pre_removal_length.finalize(),
            "gap_fraction": acc_gap_fraction.finalize(),
            "ungapped_length": acc_ungapped_length.finalize(),
            "gap_block_count": acc_gap_block_count.finalize(),
            "gap_block_length": acc_gap_block_length.finalize(),
            "fraction_fully_deleted": ffd_summary.get("mean", 0.0),
            "fraction_fully_deleted_dist": ffd_summary,
        }

        all_invariants_passed = all(
            v.get("passed", True)
            for v in invariant_results.values()
        ) if invariant_results else True

        condition_result = {
            "type": "condition",
            "regime": cond["regime"],
            "regime_label": regime_label,
            "tree_name": tree_name,
            "root_length": rl,
            "ins_rate": cond["ins_rate"],
            "del_rate": cond["del_rate"],
            "zipf_alpha": cond["zipf_alpha"],
            "truncation": cond["truncation"],
            "replicates": R,
            "seed": base_seed,
            "invariants": invariant_results,
            "invariants_passed": all_invariants_passed,
            "metrics": metrics,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

        write_jsonl(jsonl_path, condition_result)
        all_condition_results.append(condition_result)

        # Store for ordering checks (only base regimes, not robustness variants)
        summary_key = f"{regime_label}:{tree_name}:{rl}"
        condition_summaries[summary_key] = condition_result

        if args.verbose:
            gf = metrics["gap_fraction"]["mean"]
            ul = metrics["ungapped_length"]["mean"]
            al = metrics["alignment_length"]["mean"]
            logger.info(
                "  metrics: gap_frac=%.4f ungap_len=%.1f aln_len=%.1f",
                gf, ul, al,
            )

    # Ordering invariants
    ordering_results: list[dict[str, Any]] = []
    if not args.skip_ordering:
        ordering_results = check_ordering_invariants(condition_summaries)
        for r in ordering_results:
            row = {"type": "ordering_invariant", **r}
            write_jsonl(jsonl_path, row)

    # Tiny-tree differential check
    differential_result: dict[str, Any] | None = None
    if not args.skip_differential:
        logger.info("Running tiny-tree differential alignment check ...")
        differential_result = check_tiny_tree_differential(base_seed)
        write_jsonl(jsonl_path, {"type": "differential", **differential_result})

    # Summary
    print_summary(
        all_condition_results, ordering_results, differential_result,
        args.tier, R,
    )
    logger.info("JSONL output: %s", jsonl_path)

    # Return code
    all_inv_ok = all(
        r.get("invariants_passed", True) for r in all_condition_results
    )
    all_ord_ok = (
        all(r["passed"] for r in ordering_results)
        if ordering_results else True
    )
    diff_ok = differential_result["passed"] if differential_result else True

    return 0 if (all_inv_ok and all_ord_ok and diff_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
