#!/usr/bin/env python3
"""End-to-end three-phase validation harness for SIMO.

Validates the full three-phase pipeline (indels + substitutions + merge)
across a grid of substitution models, algorithms, indel regimes, trees,
and root lengths using hard invariants and cross-algorithm consistency checks.

Covers:
  - Section 6.1: Always-true invariants (per-replicate structural checks)
  - Section 6.2: Cross-algorithm consistency (matrix vs gillespie comparison)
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
from simo.simulator import Simulator  # noqa: E402

logger = logging.getLogger(__name__)

# ===================================================================== #
#  Constants                                                             #
# ===================================================================== #

TIER_REPLICATES: dict[str, int] = {
    "smoke": 50,
    "rigorous": 200,
    "publication": 1_000,
}

MODEL_SPECS: dict[str, dict[str, str]] = {
    "jc": {"sequence_type": "dna", "substitution_model": "jc"},
    "jtt": {"sequence_type": "protein", "substitution_model": "jtt"},
}

VALID_CHARS: dict[str, set[str]] = {
    "dna": {"A", "C", "G", "T", "-"},
    "protein": {
        "A", "R", "N", "D", "C", "Q", "E", "G", "H", "I",
        "L", "K", "M", "F", "P", "S", "T", "W", "Y", "V", "-",
    },
}

ALGORITHMS: list[str] = ["matrix", "gillespie"]

INDEL_REGIMES: dict[str, dict[str, float | int]] = {
    "I0": {"ins_rate": 0.0, "del_rate": 0.0, "zipf_alpha": 1.7, "truncation": 10},
    "I2": {"ins_rate": 0.2, "del_rate": 0.2, "zipf_alpha": 1.7, "truncation": 10},
    "I5": {"ins_rate": 0.05, "del_rate": 0.2, "zipf_alpha": 1.7, "truncation": 10},
}

TREES: dict[str, str] = {
    "T1": "(A:0.5,B:0.5);",
    "T2": "((A:0.2,B:0.2):0.2,(C:0.2,D:0.2):0.2);",
    "T3": "(A:0.1,(B:0.1,(C:0.1,(D:0.1,(E:0.1,F:0.1):0.1):0.1):0.1):0.1);",
    "T4": "((A:0.05,B:0.2):0.5,(C:1.0,D:0.1):0.05);",
}

ROOT_LENGTHS: list[int] = [200, 1000]

# Cross-algorithm consistency thresholds (Section 6.2)
COMPOSITION_TV_THRESHOLD: float = 0.02
PDISTANCE_DIFF_THRESHOLD: float = 0.02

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


class CompositionAccumulator:
    """Online mean accumulator for per-character frequency vectors.

    Tracks running mean of each character's frequency across replicates.
    """

    def __init__(self) -> None:
        self._accumulators: dict[str, WelfordAccumulator] = {}

    def update(self, composition: dict[str, float]) -> None:
        """Add one replicate's composition vector."""
        for char, freq in composition.items():
            if char not in self._accumulators:
                self._accumulators[char] = WelfordAccumulator()
            self._accumulators[char].update(freq)

    def finalize_mean(self) -> dict[str, float]:
        """Return mean frequency per character."""
        return {
            char: acc.mean
            for char, acc in sorted(self._accumulators.items())
        }

    def finalize(self) -> dict[str, dict[str, float]]:
        """Return full Welford summary per character."""
        return {
            char: acc.finalize()
            for char, acc in sorted(self._accumulators.items())
        }


# ===================================================================== #
#  Per-condition RNG                                                     #
# ===================================================================== #

def make_condition_rng(
    base_seed: int,
    model: str,
    algorithm: str,
    regime: str,
    tree_name: str,
    root_length: int,
) -> np.random.Generator:
    """Create a deterministic, independent RNG for one condition.

    SHA256-hashes the condition tag so every (model, algorithm, regime,
    tree, root_length) combination gets its own non-overlapping stream.
    """
    tag = f"{base_seed}:{model}:{algorithm}:{regime}:{tree_name}:{root_length}"
    digest = hashlib.sha256(tag.encode()).digest()
    entropy = list(struct.unpack("<8I", digest))
    return np.random.default_rng(np.random.SeedSequence(entropy))


# ===================================================================== #
#  Config builder and simulation runner                                  #
# ===================================================================== #

def _make_config(
    model_name: str,
    algorithm: str,
    tree_str: str,
    root_length: int,
    ins_rate: float,
    del_rate: float,
    zipf_alpha: float,
    truncation: int,
    seed: int,
) -> SimulationConfig:
    """Build a SimulationConfig for three-phase simulation."""
    spec = MODEL_SPECS[model_name]
    return SimulationConfig(
        tree=tree_str,
        root_length=root_length,
        insertion_rate=ins_rate,
        deletion_rate=del_rate,
        zipf_alpha=zipf_alpha,
        truncation=truncation,
        random_seed=seed,
        sequence_type=spec["sequence_type"],
        substitution_model=spec["substitution_model"],
        substitution_algorithm=algorithm,
        enable_substitutions=True,
        evolution_mode="three_phase",
    )


def run_single_simulation(
    model_name: str,
    algorithm: str,
    tree_str: str,
    root_length: int,
    ins_rate: float,
    del_rate: float,
    zipf_alpha: float,
    truncation: int,
    seed: int,
) -> dict[str, Any]:
    """Run one three-phase simulation via the Simulator API.

    Returns dict with 'msa', 'empty_sequence_error', and 'error_message'.
    Catches ValueError from fully-deleted sequences.
    """
    config = _make_config(
        model_name, algorithm, tree_str, root_length,
        ins_rate, del_rate, zipf_alpha, truncation, seed,
    )
    try:
        sim = Simulator(config)
        msa = sim.run_simulation()
        return {"msa": msa, "empty_sequence_error": False, "error_message": None}
    except ValueError as exc:
        if "Cannot evolve empty sequence" in str(exc):
            logger.debug("Fully deleted sequence (seed=%d): %s", seed, exc)
            return {
                "msa": None,
                "empty_sequence_error": True,
                "error_message": str(exc),
            }
        raise


# ===================================================================== #
#  Metric extraction                                                     #
# ===================================================================== #

def compute_composition(
    alignments: dict[str, Any],
    sequence_type: str,
) -> dict[str, float]:
    """Compute letter frequency vector ignoring gaps.

    All alphabet characters are present in the output (zero-filled) so
    that downstream accumulators see every character on every replicate.

    Args:
        alignments: MSA alignments dict (values are str or list[str]).
        sequence_type: "dna" or "protein" -- determines the alphabet.

    Returns:
        Dict mapping each alphabet character to its frequency (sums to
        ~1.0).  All frequencies are 0.0 when the alignment is all gaps.
    """
    alphabet = sorted(VALID_CHARS[sequence_type] - {"-"})
    counts: dict[str, int] = {c: 0 for c in alphabet}
    total = 0
    for seq in alignments.values():
        for char in seq:
            if char != "-":
                counts[char] = counts.get(char, 0) + 1
                total += 1
    if total == 0:
        return {c: 0.0 for c in alphabet}
    return {char: count / total for char, count in sorted(counts.items())}


def composition_tv_distance(
    comp_a: dict[str, float],
    comp_b: dict[str, float],
) -> float:
    """Total variation distance: 0.5 * sum(|p_i - q_i|).

    Handles mismatched key sets by treating missing keys as 0.
    """
    all_keys = set(comp_a) | set(comp_b)
    return 0.5 * sum(
        abs(comp_a.get(k, 0.0) - comp_b.get(k, 0.0)) for k in all_keys
    )


def compute_mean_pairwise_pdistance(alignments: dict[str, Any]) -> float:
    """Mean pairwise p-distance using pairwise deletion.

    For each pair of sequences, p-distance = mismatches / compared sites
    (only columns where both are non-gap).  Pairs with zero comparable
    sites are excluded from the mean.  Returns NaN when no pairs have
    comparable sites (e.g., all-gap alignments under heavy deletion).
    """
    names = sorted(alignments.keys())
    n = len(names)
    if n < 2:
        return 0.0

    total_dist = 0.0
    n_pairs = 0
    for i in range(n):
        seq_i = alignments[names[i]]
        for j in range(i + 1, n):
            seq_j = alignments[names[j]]
            compared = 0
            mismatches = 0
            for ci, cj in zip(seq_i, seq_j):
                if ci != "-" and cj != "-":
                    compared += 1
                    if ci != cj:
                        mismatches += 1
            if compared > 0:
                total_dist += mismatches / compared
                n_pairs += 1

    return total_dist / n_pairs if n_pairs > 0 else float("nan")


# ===================================================================== #
#  Invariant checks (Section 6.1)                                        #
# ===================================================================== #

def check_equal_lengths(alignments: dict[str, Any]) -> dict[str, Any]:
    """All leaf sequences have identical length."""
    lengths = {name: len(seq) for name, seq in alignments.items()}
    unique_lengths = set(lengths.values())
    if len(unique_lengths) > 1:
        return {"passed": False, "errors": [f"Unequal lengths: {lengths}"]}
    return {"passed": True, "errors": []}


def check_alphabet_validity(
    alignments: dict[str, Any],
    sequence_type: str,
) -> dict[str, Any]:
    """All characters in merged MSA are valid for the sequence type."""
    valid = VALID_CHARS[sequence_type]
    errors: list[str] = []
    for name, seq in alignments.items():
        invalid = set(seq) - valid
        if invalid:
            errors.append(f"leaf {name}: invalid chars {invalid}")
    return {"passed": len(errors) == 0, "errors": errors}


def check_determinism(
    model_name: str,
    algorithm: str,
    tree_str: str,
    root_length: int,
    ins_rate: float,
    del_rate: float,
    zipf_alpha: float,
    truncation: int,
    seed: int,
) -> dict[str, Any]:
    """Two fresh Simulators with identical seed produce identical MSA output."""
    try:
        config1 = _make_config(
            model_name, algorithm, tree_str, root_length,
            ins_rate, del_rate, zipf_alpha, truncation, seed,
        )
        config2 = _make_config(
            model_name, algorithm, tree_str, root_length,
            ins_rate, del_rate, zipf_alpha, truncation, seed,
        )
        sim1 = Simulator(config1)
        msa1 = sim1.run_simulation()
        sim2 = Simulator(config2)
        msa2 = sim2.run_simulation()

        if set(msa1.alignments.keys()) != set(msa2.alignments.keys()):
            return {"passed": False, "error": "leaf name sets differ"}
        for name in sorted(msa1.alignments):
            if list(msa1.alignments[name]) != list(msa2.alignments[name]):
                return {"passed": False, "error": f"leaf {name} sequences differ"}
        return {"passed": True}
    except ValueError as exc:
        if "Cannot evolve empty sequence" in str(exc):
            return {"passed": True, "note": "skipped (fully deleted)"}
        raise


# ===================================================================== #
#  Cross-algorithm comparison (Section 6.2)                              #
# ===================================================================== #

def check_cross_algorithm_consistency(
    matrix_data: dict[str, Any],
    gillespie_data: dict[str, Any],
) -> dict[str, Any]:
    """Compare aggregated metrics between matrix and gillespie algorithms.

    Metrics with insufficient data (NaN values or empty composition
    vectors) are skipped rather than producing false pass/fail.

    Returns dict with per-metric check results and overall pass/fail.
    """
    checks: list[dict[str, Any]] = []

    # Composition TV distance -- skip when either side has no data
    m_comp = matrix_data["composition_mean"]
    g_comp = gillespie_data["composition_mean"]
    if all(v == 0.0 for v in m_comp.values()) or all(
        v == 0.0 for v in g_comp.values()
    ):
        checks.append({
            "metric": "composition_tvd",
            "value": float("nan"),
            "threshold": COMPOSITION_TV_THRESHOLD,
            "passed": True,
            "note": "skipped: insufficient non-gap data",
        })
    else:
        tvd = composition_tv_distance(m_comp, g_comp)
        checks.append({
            "metric": "composition_tvd",
            "value": tvd,
            "threshold": COMPOSITION_TV_THRESHOLD,
            "passed": tvd <= COMPOSITION_TV_THRESHOLD,
        })

    # Mean pairwise p-distance difference -- skip when either side is NaN
    m_pd = matrix_data["pdistance_mean"]
    g_pd = gillespie_data["pdistance_mean"]
    if math.isnan(m_pd) or math.isnan(g_pd):
        checks.append({
            "metric": "pdistance_diff",
            "value": float("nan"),
            "threshold": PDISTANCE_DIFF_THRESHOLD,
            "passed": True,
            "note": "skipped: insufficient non-gap data",
        })
    else:
        pd_diff = abs(m_pd - g_pd)
        checks.append({
            "metric": "pdistance_diff",
            "value": pd_diff,
            "threshold": PDISTANCE_DIFF_THRESHOLD,
            "passed": pd_diff <= PDISTANCE_DIFF_THRESHOLD,
        })

    return {
        "checks": checks,
        "passed": all(c["passed"] for c in checks),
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


def write_jsonl(path: Path, row: dict[str, Any]) -> None:
    """Append a single JSON object as one line to a JSONL file.

    Opens and closes per row for crash safety on long HPC runs.
    """
    with open(path, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")


def _format_pass_fail(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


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
        "models": args.models,
        "algorithms": args.algorithms,
        "regimes": args.regimes,
        "trees": args.trees,
        "root_lengths": args.root_lengths,
        "n_conditions": n_conditions,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
    }


# ===================================================================== #
#  Condition builder                                                     #
# ===================================================================== #

def _build_conditions(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Build the full condition grid from CLI args.

    Each condition represents a unique (model, algorithm, regime, tree,
    root_length) combination.
    """
    conditions: list[dict[str, Any]] = []
    for model_name in args.models:
        if model_name not in MODEL_SPECS:
            logger.warning("Unknown model %s, skipping", model_name)
            continue
        spec = MODEL_SPECS[model_name]
        for algorithm in args.algorithms:
            for regime_name in args.regimes:
                if regime_name not in INDEL_REGIMES:
                    logger.warning("Unknown regime %s, skipping", regime_name)
                    continue
                params = INDEL_REGIMES[regime_name]
                for tree_name in args.trees:
                    if tree_name not in TREES:
                        logger.warning("Unknown tree %s, skipping", tree_name)
                        continue
                    for rl in args.root_lengths:
                        conditions.append({
                            "model": model_name,
                            "sequence_type": spec["sequence_type"],
                            "algorithm": algorithm,
                            "regime": regime_name,
                            "tree_name": tree_name,
                            "tree_str": TREES[tree_name],
                            "root_length": rl,
                            "ins_rate": params["ins_rate"],
                            "del_rate": params["del_rate"],
                            "zipf_alpha": params["zipf_alpha"],
                            "truncation": params["truncation"],
                        })
    return conditions


# ===================================================================== #
#  Summary printer                                                       #
# ===================================================================== #

def print_summary(
    condition_results: list[dict[str, Any]],
    cross_algorithm_results: list[dict[str, Any]],
    tier: str,
    R: int,
) -> None:
    """Print a compact summary of all validation results."""
    print(f"\n{'=' * 76}")
    print(f"  Three-Phase Validation Results -- tier={tier}, R={R:,}")
    print(f"{'=' * 76}")

    inv_pass = sum(
        1 for r in condition_results if r.get("invariants_passed", False)
    )
    inv_total = len(condition_results)
    print(f"\n--- Invariant checks: {inv_pass}/{inv_total} conditions passed ---\n")

    header = (
        f"{'Model':<6} {'Algo':<10} {'Regime':<6} {'Tree':<6} {'RootL':>6} "
        f"{'Inv':>5} {'AlnLen':>10} {'PDist':>10} {'ErrN':>5}"
    )
    print(header)
    print("-" * len(header))

    for r in condition_results:
        inv_tag = _format_pass_fail(r.get("invariants_passed", False))
        metrics = r.get("metrics", {})
        al = metrics.get("alignment_length", {})
        pd = metrics.get("pdistance", {})
        al_str = f"{al.get('mean', float('nan')):.1f}" if al else "N/A"
        pd_str = f"{pd.get('mean', float('nan')):.4f}" if pd else "N/A"
        err_count = r.get("empty_sequence_errors", 0)
        print(
            f"{r.get('model', '?'):<6} {r.get('algorithm', '?'):<10} "
            f"{r.get('regime', '?'):<6} {r.get('tree_name', '?'):<6} "
            f"{r.get('root_length', '?'):>6} {inv_tag:>5} "
            f"{al_str:>10} {pd_str:>10} {err_count:>5}"
        )

    # Cross-algorithm consistency
    if cross_algorithm_results:
        cross_pass = sum(1 for r in cross_algorithm_results if r["passed"])
        cross_total = len(cross_algorithm_results)
        print(
            f"\n--- Cross-algorithm consistency: "
            f"{cross_pass}/{cross_total} passed ---\n"
        )
        for r in cross_algorithm_results:
            tag = _format_pass_fail(r["passed"])
            detail_parts = []
            for c in r.get("checks", []):
                detail_parts.append(f"{c['metric']}={c['value']:.4f}")
            detail = ", ".join(detail_parts)
            print(
                f"  [{tag}] {r['model']}/{r['regime']}/"
                f"{r['tree_name']}/rl={r['root_length']}  {detail}"
            )
    else:
        print("\n--- Cross-algorithm consistency: skipped ---")

    # Overall
    all_inv_ok = all(
        r.get("invariants_passed", False) for r in condition_results
    )
    all_cross_ok = (
        all(r["passed"] for r in cross_algorithm_results)
        if cross_algorithm_results else True
    )
    overall = all_inv_ok and all_cross_ok
    print(f"\n{'=' * 76}")
    print(f"  Overall: {'PASS' if overall else 'FAIL'}")
    print(f"{'=' * 76}\n")


# ===================================================================== #
#  CLI                                                                   #
# ===================================================================== #

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="End-to-end three-phase validation harness for SIMO.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--tier",
        choices=list(TIER_REPLICATES.keys()),
        default="smoke",
        help="Replicate tier (default: smoke, R=50)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_SPECS.keys()),
        help="Model(s) to test (default: all)",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=ALGORITHMS,
        help="Algorithm(s) to test (default: matrix gillespie)",
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=list(INDEL_REGIMES.keys()),
        help="Indel regime(s) to test (default: all)",
    )
    parser.add_argument(
        "--trees",
        nargs="+",
        default=list(TREES.keys()),
        help="Tree(s) to test (default: all)",
    )
    parser.add_argument(
        "--root-lengths",
        nargs="+",
        type=int,
        default=ROOT_LENGTHS,
        help="Root length(s) to test (default: 200 1000)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Base random seed (default: 42)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("validation/results"),
        help="Directory for JSONL output (default: validation/results)",
    )
    parser.add_argument(
        "--skip-invariants", action="store_true",
        help="Skip per-replicate invariant checks",
    )
    parser.add_argument(
        "--skip-determinism", action="store_true",
        help="Skip determinism check",
    )
    parser.add_argument(
        "--skip-cross-algorithm", action="store_true",
        help="Skip cross-algorithm consistency checks",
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
#  Main orchestrator                                                     #
# ===================================================================== #

def main(argv: list[str] | None = None) -> int:
    """Run the three-phase validation sweep."""
    args = parse_args(argv)
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    R = TIER_REPLICATES[args.tier]
    base_seed = args.seed
    conditions = _build_conditions(args)
    total_sims = len(conditions) * R

    logger.info(
        "Three-phase validation: %d conditions x %d replicates = %d total sims",
        len(conditions), R, total_sims,
    )

    if total_sims > MAX_SIMS_WITHOUT_CONFIRM and not args.confirm_large_run:
        logger.error(
            "Total simulation count %d exceeds %d. Use --confirm-large-run.",
            total_sims, MAX_SIMS_WITHOUT_CONFIRM,
        )
        return 1

    # Output setup
    args.output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jsonl_path = args.output_dir / f"three_phase_{args.tier}_{timestamp}.jsonl"

    metadata = collect_metadata(args, len(conditions))
    metadata["total_simulations"] = total_sims
    write_jsonl(jsonl_path, metadata)
    logger.info("Results will be written to %s", jsonl_path)

    # Tracking structures
    determinism_done: set[tuple[str, str, str, int]] = set()
    all_condition_results: list[dict[str, Any]] = []
    # For cross-algorithm pairing: (model, regime, tree, rl) -> {algo: data}
    cross_algo_data: dict[
        tuple[str, str, str, int], dict[str, dict[str, Any]]
    ] = {}

    for cond_idx, cond in enumerate(conditions):
        model = cond["model"]
        algorithm = cond["algorithm"]
        regime = cond["regime"]
        tree_name = cond["tree_name"]
        tree_str = cond["tree_str"]
        rl = cond["root_length"]
        seq_type = cond["sequence_type"]

        logger.info(
            "[%d/%d] model=%s algo=%s regime=%s tree=%s rl=%d",
            cond_idx + 1, len(conditions),
            model, algorithm, regime, tree_name, rl,
        )

        cond_rng = make_condition_rng(
            base_seed, model, algorithm, regime, tree_name, rl,
        )

        # Accumulators
        acc_alignment_length = WelfordAccumulator()
        acc_pdistance = WelfordAccumulator()
        comp_acc = CompositionAccumulator()
        n_empty_errors = 0
        invariant_results: dict[str, Any] = {}
        n_equal_length_failures = 0
        n_alphabet_failures = 0

        for rep_idx in range(R):
            rep_seed = int(cond_rng.integers(0, 2**31))

            sim_result = run_single_simulation(
                model, algorithm, tree_str, rl,
                cond["ins_rate"], cond["del_rate"],
                cond["zipf_alpha"], cond["truncation"],
                rep_seed,
            )

            if sim_result["empty_sequence_error"]:
                n_empty_errors += 1
                continue

            msa = sim_result["msa"]
            alns = msa.alignments

            # Per-replicate invariants (checked on every replicate)
            if not args.skip_invariants:
                eq_check = check_equal_lengths(alns)
                if not eq_check["passed"]:
                    n_equal_length_failures += 1
                    if n_equal_length_failures == 1:
                        logger.warning(
                            "equal_length FAIL rep=%d seed=%d: %s",
                            rep_idx, rep_seed, eq_check["errors"],
                        )

                alpha_check = check_alphabet_validity(alns, seq_type)
                if not alpha_check["passed"]:
                    n_alphabet_failures += 1
                    if n_alphabet_failures == 1:
                        logger.warning(
                            "alphabet_validity FAIL rep=%d seed=%d: %s",
                            rep_idx, rep_seed, alpha_check["errors"],
                        )

            # Accumulate metrics
            first_seq = next(iter(alns.values()))
            acc_alignment_length.update(len(first_seq))
            pdist = compute_mean_pairwise_pdistance(alns)
            if not math.isnan(pdist):
                acc_pdistance.update(pdist)
            comp_acc.update(compute_composition(alns, seq_type))

        # Build invariant results from replicate-level counts
        n_valid = R - n_empty_errors
        if not args.skip_invariants and n_valid > 0:
            invariant_results["equal_length"] = {
                "passed": n_equal_length_failures == 0,
                "failures": n_equal_length_failures,
                "checked": n_valid,
            }
            invariant_results["alphabet_validity"] = {
                "passed": n_alphabet_failures == 0,
                "failures": n_alphabet_failures,
                "checked": n_valid,
            }

            if args.verbose:
                for inv_name, inv_res in invariant_results.items():
                    tag = _format_pass_fail(inv_res.get("passed", False))
                    print(f"  [{tag}] {inv_name}")

        # Determinism check (once per model/algo/tree/rl, on regime I2)
        det_key = (model, algorithm, tree_name, rl)
        if (
            not args.skip_determinism
            and regime == "I2"
            and det_key not in determinism_done
        ):
            det_seed = int(cond_rng.integers(0, 2**31))
            det_result = check_determinism(
                model, algorithm, tree_str, rl,
                cond["ins_rate"], cond["del_rate"],
                cond["zipf_alpha"], cond["truncation"],
                det_seed,
            )
            invariant_results["determinism"] = det_result
            determinism_done.add(det_key)

            if args.verbose:
                tag = _format_pass_fail(det_result.get("passed", False))
                print(f"  [{tag}] determinism")

        # Finalize metrics
        metrics = {
            "alignment_length": acc_alignment_length.finalize(),
            "pdistance": acc_pdistance.finalize(),
            "composition": comp_acc.finalize(),
        }

        all_invariants_passed = all(
            v.get("passed", True) for v in invariant_results.values()
        ) if invariant_results else True

        condition_result = {
            "type": "condition",
            "model": model,
            "algorithm": algorithm,
            "regime": regime,
            "tree_name": tree_name,
            "root_length": rl,
            "sequence_type": seq_type,
            "ins_rate": cond["ins_rate"],
            "del_rate": cond["del_rate"],
            "replicates": R,
            "seed": base_seed,
            "invariants": invariant_results,
            "invariants_passed": all_invariants_passed,
            "metrics": metrics,
            "empty_sequence_errors": n_empty_errors,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

        write_jsonl(jsonl_path, condition_result)
        all_condition_results.append(condition_result)

        # Store for cross-algorithm pairing
        cross_key = (model, regime, tree_name, rl)
        if cross_key not in cross_algo_data:
            cross_algo_data[cross_key] = {}
        cross_algo_data[cross_key][algorithm] = {
            "composition_mean": comp_acc.finalize_mean(),
            "pdistance_mean": (
                acc_pdistance.mean if acc_pdistance.n > 0 else float("nan")
            ),
        }

        if args.verbose:
            al = metrics["alignment_length"]
            pd = metrics["pdistance"]
            logger.info(
                "  metrics: aln_len=%.1f pdist=%.4f empty_err=%d",
                al.get("mean", float("nan")),
                pd.get("mean", float("nan")),
                n_empty_errors,
            )

    # Cross-algorithm consistency checks
    cross_algorithm_results: list[dict[str, Any]] = []
    if not args.skip_cross_algorithm:
        for (model, regime, tree_name, rl), algo_data in sorted(
            cross_algo_data.items()
        ):
            if "matrix" in algo_data and "gillespie" in algo_data:
                cross_result = check_cross_algorithm_consistency(
                    algo_data["matrix"], algo_data["gillespie"],
                )
                cross_result.update({
                    "type": "cross_algorithm",
                    "model": model,
                    "regime": regime,
                    "tree_name": tree_name,
                    "root_length": rl,
                })
                write_jsonl(jsonl_path, cross_result)
                cross_algorithm_results.append(cross_result)

    # Print summary
    print_summary(all_condition_results, cross_algorithm_results, args.tier, R)
    logger.info("JSONL output: %s", jsonl_path)

    # Return code
    all_inv_ok = all(
        r.get("invariants_passed", True) for r in all_condition_results
    )
    all_cross_ok = (
        all(r["passed"] for r in cross_algorithm_results)
        if cross_algorithm_results else True
    )
    return 0 if (all_inv_ok and all_cross_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
