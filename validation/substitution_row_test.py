#!/usr/bin/env python3
"""Substitution row-test validation harness.

Verifies that SIMO's substitution evolver (both matrix and Gillespie algorithms)
correctly implements the intended CTMC by running per-row tests against analytical
P(t) matrices with Hoeffding-bound acceptance criteria.

Covers:
  - Section 4.3: Per-row distribution tests for JC69 and JTT models
  - Section 4.4: Cross-algorithm consistency (matrix vs Gillespie)
  - Section 4.5: Rate-scaling invariance (mu * t equivalence)
  - Section 4.6: Discrete-gamma rate variation (mixture P_mix(t))
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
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

from simo.config import SimulationConfig
import simo.models  # noqa: F401 -- triggers @register_model decorators
from simo.models.registry import load_model
from simo.rate_variation import GammaRateVariation
from simo.substitution import SubstitutionEvolver

logger = logging.getLogger(__name__)

# ===================================================================== #
#  Constants                                                             #
# ===================================================================== #

TIER_REPLICATES: dict[str, int] = {
    "smoke": 5_000,
    "rigorous": 50_000,
    "publication": 200_000,
}

T_GRID: list[float] = [0.1, 0.5, 1.0, 2.0, 5.0]

HOEFFDING_DELTA: float = 1e-6

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "jc": {"sequence_type": "dna", "alphabet_size": 4, "substitution_model": "jc"},
    "jtt": {"sequence_type": "protein", "alphabet_size": 20, "substitution_model": "jtt"},
}

RATE_SCALING_MU: list[float] = [0.5, 1.0, 2.0]
RATE_SCALING_T: list[float] = [0.5, 1.0, 2.0]
RATE_SCALING_MATRIX_ATOL: float = 1e-6
RATE_SCALING_GILLESPIE_STATES: int = 5

CROSS_VALIDATION_REPLICATES: int = 5_000

# Cap for L>1 multisite smoke checks so publication tier isn't dominated by them.
# At L=10, each Gillespie replicate is ~10x costlier than L=1.
MULTISITE_MAX_REPLICATES: int = 5_000

# Section 4.6: Discrete-gamma rate variation
GAMMA_ALPHAS: list[float] = [0.5, 1.0, 2.0]
GAMMA_CATEGORIES: int = 4

# ===================================================================== #
#  Hoeffding bound                                                       #
# ===================================================================== #

def hoeffding_epsilon(R: int, K: int, delta: float) -> float:
    """Compute the Hoeffding-bound tolerance for categorical frequency tests.

    For R i.i.d. draws from a K-category distribution, with probability
    >= 1 - delta, every empirical frequency deviates from its true
    probability by at most epsilon.

    Uses the union-bound version: epsilon = sqrt(ln(2K / delta) / (2R)).

    Args:
        R: Number of replicates.
        K: Number of categories (alphabet size).
        delta: Failure probability (e.g. 1e-6).

    Returns:
        Maximum tolerable absolute deviation per category.
    """
    return float(np.sqrt(np.log(2.0 * K / delta) / (2.0 * R)))


# ===================================================================== #
#  Discrete-gamma mixture matrix (Section 4.6)                           #
# ===================================================================== #

def gamma_mixture_matrix(
    model: Any,
    t: float,
    gamma_alpha: float,
    gamma_categories: int,
) -> np.ndarray:
    """Compute the discrete-gamma mixture transition matrix.

    P_mix(t) = (1/k) * sum_{c=1}^{k} P(t * r_c)

    where r_c are the discrete category mean rates from Yang (1994),
    computed by SIMO's GammaRateVariation class.

    Args:
        model: Substitution model with transition_probability(t).
        t: Branch length.
        gamma_alpha: Gamma shape parameter.
        gamma_categories: Number of discrete rate categories (k).

    Returns:
        Mixture transition matrix of shape (alphabet_size, alphabet_size).
    """
    gamma_model = GammaRateVariation(gamma_alpha, gamma_categories)
    rates = gamma_model.get_rate_categories()
    k = len(rates)

    P_mix = np.zeros((model.alphabet_size, model.alphabet_size))
    for r_c in rates:
        P_mix += model.transition_probability(t * r_c)
    P_mix /= k

    return P_mix


# ===================================================================== #
#  Per-condition RNG                                                     #
# ===================================================================== #

def make_condition_rng(
    base_seed: int,
    model: str,
    algorithm: str,
    state: int,
    t: float,
    mu: float = 1.0,
) -> np.random.Generator:
    """Create a deterministic, independent RNG stream for one test condition.

    Hashes the condition parameters into a sequence of uint32 words used as
    SeedSequence entropy, so that every (model, algorithm, state, t, mu)
    combination gets its own non-overlapping stream regardless of execution
    order.

    Floats are formatted to 10 decimal places to ensure identical conditions
    always produce the same tag string, even if float values are arrived at
    via different arithmetic paths.

    Args:
        base_seed: Global seed from CLI.
        model: Model name (e.g. "jc", "jtt").
        algorithm: "matrix" or "gillespie".
        state: Starting state index.
        t: Branch length.
        mu: Substitution rate multiplier.

    Returns:
        numpy Generator seeded deterministically for this condition.
    """
    tag = f"{base_seed}:{model}:{algorithm}:{state}:{t:.10f}:{mu:.10f}"
    digest = hashlib.sha256(tag.encode()).digest()
    # Unpack full 32-byte digest as 8 uint32 words for unambiguous entropy
    entropy = list(struct.unpack("<8I", digest))
    return np.random.default_rng(np.random.SeedSequence(entropy))


# ===================================================================== #
#  Minimal config builder                                                #
# ===================================================================== #

def _make_config(
    sequence_type: str,
    substitution_model: str,
    algorithm: str,
) -> SimulationConfig:
    """Build a minimal SimulationConfig for substitution-only testing."""
    return SimulationConfig(
        tree="(A:1.0,B:1.0);",
        root_length=1,
        sequence_type=sequence_type,
        substitution_model=substitution_model,
        substitution_algorithm=algorithm,
        enable_substitutions=True,
        insertion_rate=0.0,
        deletion_rate=0.0,
    )


# ===================================================================== #
#  Core simulation helpers                                               #
# ===================================================================== #

def run_row_test_matrix(
    model: Any,
    config: SimulationConfig,
    start_state: int,
    branch_length: float,
    substitution_rate: float,
    R: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Run R matrix-method replicates via the real SubstitutionEvolver.

    Builds a length-R sequence filled with start_state and evolves it in a
    single call to SubstitutionEvolver.evolve_branch(), exercising the
    production cumsum + searchsorted sampling path.

    Args:
        model: Substitution model.
        config: SimulationConfig (algorithm must be "matrix").
        start_state: Initial state index for every site.
        branch_length: Raw branch length (unscaled).
        substitution_rate: Substitution rate multiplier.
        R: Number of replicates (treated as sequence length).
        rng: numpy Generator for this condition.

    Returns:
        Integer counts array of shape (alphabet_size,).
    """
    seq = [start_state] * R
    evolver = SubstitutionEvolver(model, config, rng, substitution_rate)
    evolved = evolver.evolve_branch(seq, branch_length)
    counts = np.bincount(evolved, minlength=model.alphabet_size)
    assert int(counts.sum()) == R, f"counts.sum()={counts.sum()} != R={R}"
    return counts


def run_row_test_gillespie(
    model: Any,
    config: SimulationConfig,
    start_state: int,
    branch_length: float,
    substitution_rate: float,
    R: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Run R Gillespie replicates for a single-site sequence.

    Exercises the real SubstitutionEvolver.evolve_branch() code path to
    validate the Gillespie event-loop logic.

    Args:
        model: Substitution model.
        config: SimulationConfig (algorithm must be "gillespie").
        start_state: Initial state index.
        branch_length: Raw branch length (unscaled).
        substitution_rate: Substitution rate multiplier.
        R: Number of replicates.
        rng: numpy Generator for this condition.

    Returns:
        Integer counts array of shape (alphabet_size,).
    """
    counts = np.zeros(model.alphabet_size, dtype=np.int64)
    evolver = SubstitutionEvolver(model, config, rng, substitution_rate)
    for _ in range(R):
        result = evolver.evolve_branch([start_state], branch_length)
        counts[result[0]] += 1
    assert int(counts.sum()) == R, f"counts.sum()={counts.sum()} != R={R}"
    return counts


# ===================================================================== #
#  Check functions                                                       #
# ===================================================================== #

def check_row_vs_analytical(
    counts: np.ndarray,
    model: Any,
    start_state: int,
    effective_time: float,
    delta: float,
) -> dict[str, Any]:
    """Compare empirical counts to analytical P(t) row via Hoeffding bound.

    Args:
        counts: Observed category counts (shape: alphabet_size).
        model: Substitution model.
        start_state: Starting state.
        effective_time: Effective evolutionary time.
        delta: Hoeffding failure probability.

    Returns:
        Result dict with pass/fail, epsilon, max error, worst state, etc.
    """
    R = int(counts.sum())
    K = model.alphabet_size
    eps = hoeffding_epsilon(R, K, delta)

    P_t = model.transition_probability(effective_time)
    p_analytical = P_t[start_state]
    p_hat = counts / R

    abs_errors = np.abs(p_hat - p_analytical)
    worst_idx = int(np.argmax(abs_errors))
    max_err = float(abs_errors[worst_idx])

    return {
        "passed": max_err <= eps,
        "epsilon": eps,
        "max_abs_error": max_err,
        "worst_state": worst_idx,
        "p_hat": float(p_hat[worst_idx]),
        "p_analytical": float(p_analytical[worst_idx]),
    }


def check_identity(
    model: Any,
    config: SimulationConfig,
    algorithm: str,
    start_state: int,
    R: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Verify that t=0 returns the start state with probability 1.

    Args:
        model: Substitution model.
        config: SimulationConfig.
        algorithm: "matrix" or "gillespie".
        start_state: Starting state.
        R: Number of replicates.
        rng: numpy Generator.

    Returns:
        Result dict with pass/fail and failure count.
    """
    if algorithm == "matrix":
        counts = run_row_test_matrix(
            model, config, start_state, 0.0, 1.0, R, rng
        )
    else:
        counts = run_row_test_gillespie(
            model, config, start_state, 0.0, 1.0, R, rng
        )

    failures = R - int(counts[start_state])
    return {
        "passed": failures == 0,
        "failures": failures,
    }


def check_cross_algorithm(
    counts_matrix: np.ndarray,
    counts_gillespie: np.ndarray,
    R: int,
    K: int,
    delta: float,
) -> dict[str, Any]:
    """Compare matrix and Gillespie empirical distributions.

    Two independent samples of size R from the same distribution should
    agree within 2 * epsilon (triangle inequality on Hoeffding bounds).

    Args:
        counts_matrix: Counts from matrix algorithm.
        counts_gillespie: Counts from Gillespie algorithm.
        R: Replicates per algorithm.
        K: Alphabet size.
        delta: Hoeffding failure probability.

    Returns:
        Result dict with pass/fail, threshold, max diff, worst state.
    """
    assert int(counts_matrix.sum()) == R, f"matrix counts.sum()={counts_matrix.sum()} != R={R}"
    assert int(counts_gillespie.sum()) == R, f"gillespie counts.sum()={counts_gillespie.sum()} != R={R}"

    eps = hoeffding_epsilon(R, K, delta)
    threshold = 2.0 * eps

    p_matrix = counts_matrix / R
    p_gillespie = counts_gillespie / R

    abs_diffs = np.abs(p_matrix - p_gillespie)
    worst_idx = int(np.argmax(abs_diffs))
    max_diff = float(abs_diffs[worst_idx])

    return {
        "passed": max_diff <= threshold,
        "max_abs_diff": max_diff,
        "threshold": threshold,
        "worst_state": worst_idx,
    }


def check_rate_scaling_matrix(
    model: Any,
    t: float,
    mu: float,
    atol: float,
) -> dict[str, Any]:
    """Verify P(t * mu) == P(t; rate=mu) at the matrix level.

    This is a deterministic check (no sampling): the analytical P(t * mu)
    must match P(t) computed with effective_time = t * mu.

    Note: for JC and JTT, transition_probability_with_rate(t, mu) is
    implemented as transition_probability(t * mu), so this reduces to
    f(x) == f(x). It still has value as a **contract test** that guards
    against future models whose rate-scaling path might diverge from
    manual time scaling. Could be strengthened with scipy.linalg.expm.

    Args:
        model: Substitution model.
        t: Branch length.
        mu: Substitution rate.
        atol: Absolute tolerance.

    Returns:
        Result dict with pass/fail and max absolute difference.
    """
    P_direct = model.transition_probability(t * mu)
    P_rate = model.transition_probability_with_rate(t, mu)

    diff = np.abs(P_direct - P_rate)
    max_diff = float(diff.max())

    return {
        "passed": max_diff <= atol,
        "max_abs_diff": max_diff,
        "atol": atol,
    }


def check_rate_scaling_distributional(
    model: Any,
    config: SimulationConfig,
    start_state: int,
    t: float,
    mu: float,
    R: int,
    delta: float,
    base_seed: int,
) -> dict[str, Any]:
    """Verify rate-scaling invariance via Gillespie sampling.

    Simulates with (branch_length=t, substitution_rate=mu) and compares
    the empirical distribution to the analytical P(t*mu)[start_state].

    Args:
        model: Substitution model.
        config: SimulationConfig (algorithm=gillespie).
        start_state: Starting state.
        t: Branch length.
        mu: Substitution rate.
        R: Number of replicates.
        delta: Hoeffding failure probability.
        base_seed: Base seed for per-condition RNG.

    Returns:
        Result dict with pass/fail, max diff, threshold.
    """
    model_name = model.name
    rng = make_condition_rng(base_seed, model_name, "gillespie_ratescale", start_state, t, mu)

    counts = run_row_test_gillespie(model, config, start_state, t, mu, R, rng)

    effective_time = t * mu
    K = model.alphabet_size
    eps = hoeffding_epsilon(R, K, delta)

    P_t = model.transition_probability(effective_time)
    p_analytical = P_t[start_state]
    p_hat = counts / R

    abs_errors = np.abs(p_hat - p_analytical)
    worst_idx = int(np.argmax(abs_errors))
    max_err = float(abs_errors[worst_idx])

    return {
        "passed": max_err <= eps,
        "max_abs_diff": max_err,
        "threshold": eps,
        "worst_state": worst_idx,
    }


def check_rate_scaling_empirical(
    model: Any,
    config: SimulationConfig,
    start_state: int,
    t: float,
    mu: float,
    R: int,
    delta: float,
    base_seed: int,
) -> dict[str, Any]:
    """Compare two Gillespie estimators: P_hat(t; mu) vs P_hat(mu*t; 1).

    Both paths use the real Gillespie evolver. If rate-scaling is correct,
    they sample from the same distribution and should agree within 2*epsilon
    (triangle inequality on two independent Hoeffding bounds).

    This complements check_rate_scaling_distributional by removing the
    analytical P(t) as the sole reference, matching the plan's Section 4.5
    "compare two estimators" framing.

    Args:
        model: Substitution model.
        config: SimulationConfig (algorithm=gillespie).
        start_state: Starting state.
        t: Branch length for the scaled path.
        mu: Substitution rate for the scaled path.
        R: Number of replicates per path.
        delta: Hoeffding failure probability.
        base_seed: Base seed for per-condition RNG.

    Returns:
        Result dict with pass/fail, max diff, threshold, worst state.
    """
    model_name = model.name
    K = model.alphabet_size

    # Path A: branch_length=t, substitution_rate=mu
    rng_a = make_condition_rng(
        base_seed, model_name, "gillespie_ratescale_emp_a", start_state, t, mu
    )
    counts_a = run_row_test_gillespie(model, config, start_state, t, mu, R, rng_a)

    # Path B: branch_length=mu*t, substitution_rate=1.0
    rng_b = make_condition_rng(
        base_seed, model_name, "gillespie_ratescale_emp_b", start_state, t, mu
    )
    counts_b = run_row_test_gillespie(model, config, start_state, mu * t, 1.0, R, rng_b)

    eps = hoeffding_epsilon(R, K, delta)
    threshold = 2.0 * eps

    p_a = counts_a / R
    p_b = counts_b / R

    abs_diffs = np.abs(p_a - p_b)
    worst_idx = int(np.argmax(abs_diffs))
    max_diff = float(abs_diffs[worst_idx])

    return {
        "passed": max_diff <= threshold,
        "max_abs_diff": max_diff,
        "threshold": threshold,
        "worst_state": worst_idx,
    }


# ===================================================================== #
#  L>1 Gillespie site-selection smoke check                              #
# ===================================================================== #

def check_multisite_gillespie(
    model: Any,
    config: SimulationConfig,
    start_states: list[int],
    branch_length: float,
    R: int,
    delta: float,
    base_seed: int,
) -> dict[str, Any]:
    """Verify Gillespie correctness for L>1 sequences (site-selection path).

    Runs R replicates of a multi-site sequence through the Gillespie evolver,
    then checks that each site's empirical distribution matches its analytical
    P(t) row. This exercises the rng.choice(L, p=exit_r/total_r) site-selection
    logic that is trivially bypassed when L=1.

    Args:
        model: Substitution model.
        config: SimulationConfig (algorithm=gillespie).
        start_states: Initial state for each site (length = L).
        branch_length: Branch length.
        R: Number of replicates.
        delta: Hoeffding failure probability.
        base_seed: Base seed for per-condition RNG.

    Returns:
        Result dict with overall pass/fail, per-site max errors, epsilon.
    """
    model_name = model.name
    L = len(start_states)
    K = model.alphabet_size

    rng = make_condition_rng(
        base_seed, model_name, "gillespie_multisite", L, branch_length
    )
    evolver = SubstitutionEvolver(model, config, rng, substitution_rate=1.0)

    # Accumulate per-site counts across R replicates
    site_counts = np.zeros((L, K), dtype=np.int64)
    for _ in range(R):
        evolved = evolver.evolve_branch(list(start_states), branch_length)
        for site_idx, state in enumerate(evolved):
            site_counts[site_idx, state] += 1

    # Check each site against its analytical P(t) row
    P_t = model.transition_probability(branch_length)
    eps = hoeffding_epsilon(R, K, delta)

    site_errors = []
    all_passed = True
    worst_site = -1
    worst_err = 0.0

    for site_idx in range(L):
        p_hat = site_counts[site_idx] / R
        p_analytical = P_t[start_states[site_idx]]
        max_err = float(np.max(np.abs(p_hat - p_analytical)))
        site_errors.append(max_err)
        if max_err > eps:
            all_passed = False
        if max_err > worst_err:
            worst_err = max_err
            worst_site = site_idx

    return {
        "passed": all_passed,
        "epsilon": eps,
        "max_abs_error": worst_err,
        "worst_site": worst_site,
        "worst_site_start_state": start_states[worst_site] if worst_site >= 0 else -1,
        "num_sites": L,
        "site_errors": site_errors,
    }


def check_multisite_matrix(
    model: Any,
    config: SimulationConfig,
    start_states: list[int],
    branch_length: float,
    R: int,
    delta: float,
    base_seed: int,
) -> dict[str, Any]:
    """Verify matrix evolver correctness for L>1 sequences with mixed states.

    Runs R replicates of a multi-site sequence with heterogeneous start states
    through SubstitutionEvolver in matrix mode, then checks each site's
    empirical distribution against its analytical P(t) row. This catches
    site-to-row mapping bugs in the vectorized array-indexing / searchsorted
    path that homogeneous-per-row tests cannot detect.

    Args:
        model: Substitution model.
        config: SimulationConfig (algorithm=matrix).
        start_states: Initial state for each site (length = L).
        branch_length: Branch length.
        R: Number of replicates.
        delta: Hoeffding failure probability.
        base_seed: Base seed for per-condition RNG.

    Returns:
        Result dict with overall pass/fail, per-site max errors, epsilon.
    """
    model_name = model.name
    L = len(start_states)
    K = model.alphabet_size

    rng = make_condition_rng(
        base_seed, model_name, "matrix_multisite", L, branch_length
    )
    evolver = SubstitutionEvolver(model, config, rng, substitution_rate=1.0)

    # Accumulate per-site counts across R replicates
    site_counts = np.zeros((L, K), dtype=np.int64)
    for _ in range(R):
        evolved = evolver.evolve_branch(list(start_states), branch_length)
        for site_idx, state in enumerate(evolved):
            site_counts[site_idx, state] += 1

    # Check each site against its analytical P(t) row
    P_t = model.transition_probability(branch_length)
    eps = hoeffding_epsilon(R, K, delta)

    site_errors = []
    all_passed = True
    worst_site = -1
    worst_err = 0.0

    for site_idx in range(L):
        p_hat = site_counts[site_idx] / R
        p_analytical = P_t[start_states[site_idx]]
        max_err = float(np.max(np.abs(p_hat - p_analytical)))
        site_errors.append(max_err)
        if max_err > eps:
            all_passed = False
        if max_err > worst_err:
            worst_err = max_err
            worst_site = site_idx

    return {
        "passed": all_passed,
        "epsilon": eps,
        "max_abs_error": worst_err,
        "worst_site": worst_site,
        "worst_site_start_state": start_states[worst_site] if worst_site >= 0 else -1,
        "num_sites": L,
        "site_errors": site_errors,
    }


# ===================================================================== #
#  Discrete-gamma row tests (Section 4.6)                                #
# ===================================================================== #

def run_gamma_row_test_matrix(
    model: Any,
    config: SimulationConfig,
    start_state: int,
    branch_length: float,
    gamma_alpha: float,
    gamma_categories: int,
    R: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Run R matrix-method replicates with per-site gamma rate variation.

    Creates a length-R sequence (all start_state), assigns random gamma
    categories to each site, and evolves in a single call. The empirical
    end-state distribution should match P_mix(t).

    Args:
        model: Substitution model.
        config: SimulationConfig (algorithm must be "matrix").
        start_state: Initial state index for every site.
        branch_length: Branch length.
        gamma_alpha: Gamma shape parameter.
        gamma_categories: Number of discrete rate categories.
        R: Number of replicates (treated as sequence length).
        rng: numpy Generator for this condition.

    Returns:
        Integer counts array of shape (alphabet_size,).
    """
    gamma_model = GammaRateVariation(gamma_alpha, gamma_categories)
    site_cats = gamma_model.assign_site_categories(R, rng)
    site_rates = gamma_model.get_site_rate_multipliers(site_cats)

    seq = [start_state] * R
    evolver = SubstitutionEvolver(model, config, rng, substitution_rate=1.0)
    evolver.set_site_rate_multipliers(site_rates)
    evolved = evolver.evolve_branch(seq, branch_length)

    counts = np.bincount(evolved, minlength=model.alphabet_size)
    assert int(counts.sum()) == R, f"counts.sum()={counts.sum()} != R={R}"
    return counts


def run_gamma_row_test_gillespie(
    model: Any,
    config: SimulationConfig,
    start_state: int,
    branch_length: float,
    gamma_alpha: float,
    gamma_categories: int,
    R: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Run R Gillespie replicates with per-replicate gamma category sampling.

    For each replicate, randomly picks a gamma category and evolves a
    single site at the corresponding rate. Over R replicates the empirical
    distribution converges to P_mix(t).

    Args:
        model: Substitution model.
        config: SimulationConfig (algorithm must be "gillespie").
        start_state: Initial state index.
        branch_length: Branch length.
        gamma_alpha: Gamma shape parameter.
        gamma_categories: Number of discrete rate categories.
        R: Number of replicates.
        rng: numpy Generator for this condition.

    Returns:
        Integer counts array of shape (alphabet_size,).
    """
    gamma_model = GammaRateVariation(gamma_alpha, gamma_categories)
    rates = gamma_model.get_rate_categories()
    k = len(rates)

    counts = np.zeros(model.alphabet_size, dtype=np.int64)
    evolver = SubstitutionEvolver(model, config, rng, substitution_rate=1.0)

    for _ in range(R):
        cat = rng.integers(0, k)
        rate_mult = np.array([rates[cat]])
        evolver.set_site_rate_multipliers(rate_mult)
        result = evolver.evolve_branch([start_state], branch_length)
        counts[result[0]] += 1

    assert int(counts.sum()) == R, f"counts.sum()={counts.sum()} != R={R}"
    return counts


def check_gamma_row_vs_mixture(
    counts: np.ndarray,
    model: Any,
    start_state: int,
    branch_length: float,
    gamma_alpha: float,
    gamma_categories: int,
    delta: float,
) -> dict[str, Any]:
    """Compare empirical counts to analytical gamma-mixture P_mix(t) row.

    Args:
        counts: Observed category counts (shape: alphabet_size).
        model: Substitution model.
        start_state: Starting state.
        branch_length: Branch length.
        gamma_alpha: Gamma shape parameter.
        gamma_categories: Number of discrete rate categories.
        delta: Hoeffding failure probability.

    Returns:
        Result dict with pass/fail, epsilon, max error, worst state.
    """
    R = int(counts.sum())
    K = model.alphabet_size
    eps = hoeffding_epsilon(R, K, delta)

    P_mix = gamma_mixture_matrix(model, branch_length, gamma_alpha, gamma_categories)
    p_analytical = P_mix[start_state]
    p_hat = counts / R

    abs_errors = np.abs(p_hat - p_analytical)
    worst_idx = int(np.argmax(abs_errors))
    max_err = float(abs_errors[worst_idx])

    return {
        "passed": max_err <= eps,
        "epsilon": eps,
        "max_abs_error": max_err,
        "worst_state": worst_idx,
        "p_hat": float(p_hat[worst_idx]),
        "p_analytical": float(p_analytical[worst_idx]),
    }


# ===================================================================== #
#  Cross-validation (startup sanity check)                               #
# ===================================================================== #

def cross_validate_matrix_path(
    base_seed: int,
    model_names: list[str] | None = None,
) -> None:
    """Verify that the matrix evolver produces distributions matching P(t).

    For each (model, start_state, t, substitution_rate) condition, runs the
    real SubstitutionEvolver in matrix mode via run_row_test_matrix and
    compares the empirical distribution to the analytical P(t) row using a
    Hoeffding bound.

    Validates the analytical P(t) used as the reference for both matrix and
    Gillespie row tests, so it runs regardless of the selected algorithm.

    Args:
        base_seed: Global seed from CLI.
        model_names: Models to validate. If None, validates all models.

    Raises:
        RuntimeError: If any cross-validation condition fails.
    """
    R = CROSS_VALIDATION_REPLICATES
    delta_global = 1e-4

    if model_names is None:
        model_names = list(MODEL_SPECS.keys())

    conditions: list[tuple[str, str, str, int, float, float]] = []
    # (model_name, sequence_type, substitution_model, start_state, t, mu)

    if "jc" in model_names:
        # JC: all 4 states, subset of T_GRID, with and without rate scaling
        for state in range(4):
            for t in [0.5, 1.0, 2.0]:
                conditions.append(("jc", "dna", "jc", state, t, 1.0))
        # JC with substitution_rate != 1.0
        for state in range(4):
            conditions.append(("jc", "dna", "jc", state, 1.0, 2.0))

    if "jtt" in model_names:
        # JTT: first 5 states, subset of T_GRID, with and without rate scaling
        for state in range(5):
            for t in [0.5, 1.0]:
                conditions.append(("jtt", "protein", "jtt", state, t, 1.0))
        # JTT with substitution_rate != 1.0
        for state in range(5):
            conditions.append(("jtt", "protein", "jtt", state, 0.5, 2.0))

    n_conditions = len(conditions)
    delta_per_test = delta_global / n_conditions
    n_passed = 0

    for model_name, seq_type, sub_model, state, t, mu in conditions:
        model = load_model(model_name)
        config = _make_config(seq_type, sub_model, "matrix")
        K = model.alphabet_size

        rng = make_condition_rng(base_seed, model_name, "matrix_xval", state, t, mu)
        counts = run_row_test_matrix(model, config, state, t, mu, R, rng)

        eps = hoeffding_epsilon(R, K, delta_per_test)
        effective_time = t * mu
        P_t = model.transition_probability(effective_time)
        p_analytical = P_t[state]
        p_hat = counts / R
        max_err = float(np.max(np.abs(p_hat - p_analytical)))

        if max_err > eps:
            raise RuntimeError(
                f"Cross-validation FAILED: {model_name} state={state} "
                f"t={t} mu={mu} max_err={max_err:.6f} > eps={eps:.6f}. "
                f"p_hat={p_hat}, p_analytical={p_analytical}"
            )
        n_passed += 1

    logger.info(
        "Cross-validation passed: %d/%d conditions (JC + JTT, multiple "
        "states/times/rates)", n_passed, n_conditions
    )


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


def _scipy_version() -> str:
    """Return scipy version string, or 'not installed'."""
    try:
        import scipy
        return scipy.__version__
    except ImportError:
        return "not installed"


def collect_metadata(args: argparse.Namespace) -> dict[str, Any]:
    """Build a metadata header dict from CLI args and environment."""
    return {
        "type": "metadata",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "simo_git_sha": _git_sha(),
        "uv_lock_sha256": _uv_lock_hash(),
        "tier": args.tier,
        "replicates": TIER_REPLICATES[args.tier],
        "delta": HOEFFDING_DELTA,
        "seed": args.seed,
        "models": args.models,
        "algorithms": args.algorithms,
        "t_grid": T_GRID,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": _scipy_version(),
    }


def write_jsonl(path: Path, row: dict[str, Any]) -> None:
    """Append a single JSON object as one line to a JSONL file.

    Opens and closes the file per row intentionally: publication-tier runs
    can take hours, and per-row flush ensures partial results survive crashes
    or OOM kills on HPC nodes. The I/O overhead is negligible compared to the
    simulation cost per condition.
    """
    with open(path, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")


def _format_pass_fail(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


# ===================================================================== #
#  Summary printer                                                       #
# ===================================================================== #

def print_summary(
    results: list[dict[str, Any]],
    tier: str,
    R: int,
    delta: float,
) -> None:
    """Print a compact summary table of all test results."""
    total = len(results)
    passed = sum(1 for r in results if r.get("passed", False))

    print(f"\n=== Substitution Row Test Results ===")
    bonferroni_tag = " (Bonferroni)" if delta < HOEFFDING_DELTA else ""
    print(f"Tier: {tier} (R={R:,}), delta={delta:.2e}{bonferroni_tag}\n")

    # Build per-(model, algorithm) aggregation
    summary: dict[tuple[str, str], dict[str, str]] = {}

    def _ensure_key(k: tuple[str, str]) -> None:
        if k not in summary:
            summary[k] = {"Identity": "--", "CrossAlg": "--", "RateScale": "--", "L>1": "--"}
            for t_val in T_GRID:
                summary[k][f"t={t_val}"] = "--"

    def _merge(col: str, k: tuple[str, str], p: bool) -> None:
        prev = summary[k].get(col, "--")
        if prev == "--":
            summary[k][col] = _format_pass_fail(p)
        elif prev == "PASS" and not p:
            summary[k][col] = "FAIL"

    for r in results:
        rtype = r["type"]
        p = r["passed"]
        model_name = r.get("model", "?")

        if rtype == "cross_algorithm":
            # Attribute cross-algorithm to the gillespie row
            ca_key = (model_name, "gillespie")
            _ensure_key(ca_key)
            _merge("CrossAlg", ca_key, p)
            continue

        key = (model_name, r.get("algorithm", "?"))
        _ensure_key(key)

        if rtype == "identity":
            _merge("Identity", key, p)
        elif rtype == "row_test":
            _merge(f"t={r['branch_length']}", key, p)
        elif rtype in ("rate_scaling_matrix", "rate_scaling_gillespie", "rate_scaling_empirical"):
            _merge("RateScale", key, p)
        elif rtype in ("multisite_gillespie", "multisite_matrix"):
            _merge("L>1", key, p)

    # Print table
    t_headers = [f"t={t}" for t in T_GRID]
    header_cols = ["Model", "Algorithm", "Identity"] + t_headers + ["CrossAlg", "RateScale", "L>1"]
    header = "  ".join(f"{h:<10}" for h in header_cols)
    print(header)
    print("-" * len(header))

    for (model_name, algo), cols in sorted(summary.items()):
        row_vals = [
            f"{model_name.upper():<10}",
            f"{algo:<10}",
            f"{cols['Identity']:<10}",
        ]
        for t in T_GRID:
            row_vals.append(f"{cols.get(f't={t}', '--'):<10}")
        row_vals.append(f"{cols['CrossAlg']:<10}")
        row_vals.append(f"{cols['RateScale']:<10}")
        row_vals.append(f"{cols['L>1']:<10}")
        print("  ".join(row_vals))

    print(f"\nOverall: {passed}/{total} passed")


def print_gamma_summary(
    results: list[dict[str, Any]],
    tier: str,
    R: int,
    delta: float,
) -> None:
    """Print a compact summary table of gamma row-test results."""
    gamma_results = [r for r in results if r["type"] == "gamma_row_test"]
    if not gamma_results:
        return

    total = len(gamma_results)
    passed = sum(1 for r in gamma_results if r["passed"])

    print("\n=== Section 4.6: Discrete-Gamma Rate Variation ===")
    print(f"Tier: {tier} (R={R:,}), delta={delta:.2e}\n")

    # Build per-(model, algorithm, alpha) aggregation
    summary: dict[tuple[str, str, float], dict[str, str]] = {}

    for r in gamma_results:
        key = (r["model"], r["algorithm"], r["gamma_alpha"])
        if key not in summary:
            summary[key] = {}
        col = f"t={r['branch_length']}"
        prev = summary[key].get(col, "--")
        if prev == "--":
            summary[key][col] = _format_pass_fail(r["passed"])
        elif prev == "PASS" and not r["passed"]:
            summary[key][col] = "FAIL"

    t_headers = [f"t={t}" for t in T_GRID]
    header_cols = ["Model", "Algorithm", "Alpha"] + t_headers
    header = "  ".join(f"{h:<10}" for h in header_cols)
    print(header)
    print("-" * len(header))

    for (model_name, algo, alpha), cols in sorted(summary.items()):
        row_vals = [
            f"{model_name.upper():<10}",
            f"{algo:<10}",
            f"{alpha:<10.1f}",
        ]
        for t in T_GRID:
            row_vals.append(f"{cols.get(f't={t}', '--'):<10}")
        print("  ".join(row_vals))

    print(f"\nGamma tests: {passed}/{total} passed")


# ===================================================================== #
#  Condition counting (for Bonferroni correction)                        #
# ===================================================================== #

def _count_conditions(
    model_names: list[str],
    algorithms: list[str],
    run_cross: bool,
    skip_rate_scaling: bool,
    include_gamma: bool = False,
) -> int:
    """Count total Hoeffding-tested conditions for Bonferroni allocation.

    Mirrors the loop structure in main() so delta can be divided before any
    tests run. Only counts conditions that use a Hoeffding epsilon (excludes
    deterministic matrix rate-scaling checks and identity checks).
    """
    n = 0
    for model_name in model_names:
        K = MODEL_SPECS[model_name]["alphabet_size"]
        # Row tests: per algorithm, per t, per start state
        n += len(algorithms) * len(T_GRID) * K
        # Cross-algorithm: per t, per start state
        if run_cross:
            n += len(T_GRID) * K
        if not skip_rate_scaling:
            for algo in algorithms:
                if algo == "gillespie":
                    num_states = min(RATE_SCALING_GILLESPIE_STATES, K)
                    # Distributional: per t, per mu, per state
                    n += len(RATE_SCALING_T) * len(RATE_SCALING_MU) * num_states
                    # Empirical (skip mu=1.0): per t, per mu!=1, per state
                    n_mu = sum(1 for mu in RATE_SCALING_MU if mu != 1.0)
                    n += len(RATE_SCALING_T) * n_mu * num_states
        # Multisite: 2 time points per algorithm present
        if "gillespie" in algorithms:
            n += 2
        if "matrix" in algorithms:
            n += 2
        # Gamma: per algorithm, per alpha, per t, per start state
        if include_gamma:
            n += len(algorithms) * len(GAMMA_ALPHAS) * len(T_GRID) * K
    return n


# ===================================================================== #
#  Main orchestrator                                                     #
# ===================================================================== #

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Substitution row-test validation harness for SIMO.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--tier",
        choices=list(TIER_REPLICATES.keys()),
        default="smoke",
        help="Replicate tier (default: smoke, R=5000)",
    )
    parser.add_argument(
        "--models",
        choices=["jc", "jtt", "all"],
        default="all",
        help="Which models to test (default: all)",
    )
    parser.add_argument(
        "--algorithms",
        choices=["matrix", "gillespie", "all"],
        default="all",
        help="Which algorithms to test (default: all)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Base random seed (default: 42)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("validation/results"),
        help="Directory for JSONL output (default: validation/results)",
    )
    parser.add_argument(
        "--skip-identity", action="store_true", help="Skip t=0 identity checks"
    )
    parser.add_argument(
        "--skip-cross-algorithm",
        action="store_true",
        help="Skip cross-algorithm consistency checks (Section 4.4)",
    )
    parser.add_argument(
        "--skip-rate-scaling",
        action="store_true",
        help="Skip rate-scaling invariance checks (Section 4.5)",
    )
    parser.add_argument(
        "--include-gamma",
        action="store_true",
        help="Include discrete-gamma rate variation tests (Section 4.6)",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print per-condition details"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the substitution row-test validation suite.

    Returns:
        0 if all tests pass, 1 if any test fails.
    """
    args = parse_args(argv)

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    R = TIER_REPLICATES[args.tier]
    base_seed = args.seed

    # Resolve which models and algorithms to run
    model_names = list(MODEL_SPECS.keys()) if args.models == "all" else [args.models]
    algorithms = ["matrix", "gillespie"] if args.algorithms == "all" else [args.algorithms]
    run_cross = (
        not args.skip_cross_algorithm
        and "matrix" in algorithms
        and "gillespie" in algorithms
    )

    # Bonferroni correction at rigorous/publication tiers to control
    # suite-level false-positive rate at HOEFFDING_DELTA.
    n_conditions = _count_conditions(
        model_names, algorithms, run_cross, args.skip_rate_scaling,
        include_gamma=args.include_gamma,
    )
    if args.tier in ("rigorous", "publication") and n_conditions > 0:
        delta = HOEFFDING_DELTA / n_conditions
    else:
        delta = HOEFFDING_DELTA

    # Output setup
    args.output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jsonl_path = args.output_dir / f"sub_row_{args.tier}_{timestamp}.jsonl"

    # Write metadata header (include Bonferroni state)
    metadata = collect_metadata(args)
    metadata["bonferroni_applied"] = delta < HOEFFDING_DELTA
    metadata["n_conditions"] = n_conditions
    metadata["delta_per_test"] = delta
    metadata["include_gamma"] = args.include_gamma
    if args.include_gamma:
        metadata["gamma_alphas"] = GAMMA_ALPHAS
        metadata["gamma_categories"] = GAMMA_CATEGORIES
    write_jsonl(jsonl_path, metadata)
    logger.info("Results will be written to %s", jsonl_path)

    # Startup cross-validation (scoped to selected models)
    logger.info("Running startup cross-validation (matrix evolver vs analytical P(t)) ...")
    cross_validate_matrix_path(base_seed, model_names=model_names)
    logger.info("Startup cross-validation passed.")

    all_results: list[dict[str, Any]] = []

    for model_name in model_names:
        spec = MODEL_SPECS[model_name]
        K = spec["alphabet_size"]
        model = load_model(model_name)
        if model.alphabet_size != K:
            raise RuntimeError(
                f"MODEL_SPECS[{model_name!r}] has alphabet_size={K} but "
                f"loaded model reports alphabet_size={model.alphabet_size}"
            )
        eps = hoeffding_epsilon(R, K, delta)

        logger.info(
            "Model: %s (K=%d), R=%d, epsilon=%.6f", model_name.upper(), K, R, eps
        )

        # Build configs for each algorithm
        configs: dict[str, SimulationConfig] = {}
        for algo in algorithms:
            configs[algo] = _make_config(
                spec["sequence_type"], spec["substitution_model"], algo
            )

        # ---- Identity checks (t=0) ----
        if not args.skip_identity:
            for algo in algorithms:
                for state in range(K):
                    rng = make_condition_rng(base_seed, model_name, algo, state, 0.0)
                    result = check_identity(model, configs[algo], algo, state, R, rng)
                    row = {
                        "type": "identity",
                        "model": model_name,
                        "algorithm": algo,
                        "start_state": state,
                        "branch_length": 0.0,
                        "substitution_rate": 1.0,
                        "replicates": R,
                        "seed": base_seed,
                        "passed": result["passed"],
                        "failures": result["failures"],
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    write_jsonl(jsonl_path, row)
                    all_results.append(row)

                    if args.verbose:
                        tag = _format_pass_fail(result["passed"])
                        print(
                            f"  [{tag}] {model_name}/{algo} identity "
                            f"state={state} failures={result['failures']}"
                        )

        # ---- Row tests (Section 4.3) ----
        # Store counts for cross-algorithm comparison
        counts_store: dict[tuple[float, int, str], np.ndarray] = {}

        for algo in algorithms:
            for t in T_GRID:
                for state in range(K):
                    rng = make_condition_rng(base_seed, model_name, algo, state, t)

                    if algo == "matrix":
                        counts = run_row_test_matrix(
                            model, configs[algo], state, t, 1.0, R, rng
                        )
                    else:
                        counts = run_row_test_gillespie(
                            model, configs[algo], state, t, 1.0, R, rng
                        )

                    counts_store[(t, state, algo)] = counts

                    result = check_row_vs_analytical(
                        counts, model, state, t, delta
                    )
                    row = {
                        "type": "row_test",
                        "model": model_name,
                        "algorithm": algo,
                        "start_state": state,
                        "branch_length": t,
                        "substitution_rate": 1.0,
                        "replicates": R,
                        "seed": base_seed,
                        "passed": result["passed"],
                        "epsilon": result["epsilon"],
                        "max_abs_error": result["max_abs_error"],
                        "worst_state": result["worst_state"],
                        "p_hat": result["p_hat"],
                        "p_analytical": result["p_analytical"],
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    write_jsonl(jsonl_path, row)
                    all_results.append(row)

                    if args.verbose:
                        tag = _format_pass_fail(result["passed"])
                        print(
                            f"  [{tag}] {model_name}/{algo} t={t} "
                            f"state={state} err={result['max_abs_error']:.6f} "
                            f"eps={result['epsilon']:.6f}"
                        )

        # ---- Cross-algorithm (Section 4.4) ----
        if run_cross:
            for t in T_GRID:
                for state in range(K):
                    c_matrix = counts_store.get((t, state, "matrix"))
                    c_gillespie = counts_store.get((t, state, "gillespie"))
                    if c_matrix is None or c_gillespie is None:
                        continue

                    result = check_cross_algorithm(c_matrix, c_gillespie, R, K, delta)
                    row = {
                        "type": "cross_algorithm",
                        "model": model_name,
                        "algorithm": "cross",
                        "start_state": state,
                        "branch_length": t,
                        "substitution_rate": 1.0,
                        "replicates": R,
                        "seed": base_seed,
                        "passed": result["passed"],
                        "max_abs_diff": result["max_abs_diff"],
                        "threshold": result["threshold"],
                        "worst_state": result["worst_state"],
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    write_jsonl(jsonl_path, row)
                    all_results.append(row)

                    if args.verbose:
                        tag = _format_pass_fail(result["passed"])
                        print(
                            f"  [{tag}] {model_name}/cross t={t} "
                            f"state={state} diff={result['max_abs_diff']:.6f} "
                            f"thresh={result['threshold']:.6f}"
                        )

        # ---- Rate-scaling (Section 4.5) ----
        if not args.skip_rate_scaling:
            # Matrix-level deterministic check
            for algo in algorithms:
                if algo == "matrix":
                    for t in RATE_SCALING_T:
                        for mu in RATE_SCALING_MU:
                            result = check_rate_scaling_matrix(
                                model, t, mu, RATE_SCALING_MATRIX_ATOL
                            )
                            row = {
                                "type": "rate_scaling_matrix",
                                "model": model_name,
                                "algorithm": "matrix",
                                "start_state": -1,
                                "branch_length": t,
                                "substitution_rate": mu,
                                "mu": mu,
                                "replicates": 0,
                                "seed": base_seed,
                                "passed": result["passed"],
                                "max_abs_diff": result["max_abs_diff"],
                                "atol": result["atol"],
                                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            }
                            write_jsonl(jsonl_path, row)
                            all_results.append(row)

                            if args.verbose:
                                tag = _format_pass_fail(result["passed"])
                                print(
                                    f"  [{tag}] {model_name}/matrix rate_scale "
                                    f"t={t} mu={mu} diff={result['max_abs_diff']:.2e}"
                                )

                elif algo == "gillespie":
                    # Distributional check on a subset of states
                    num_states = min(RATE_SCALING_GILLESPIE_STATES, K)
                    for t in RATE_SCALING_T:
                        for mu in RATE_SCALING_MU:
                            for state in range(num_states):
                                result = check_rate_scaling_distributional(
                                    model, configs["gillespie"], state,
                                    t, mu, R, delta, base_seed,
                                )
                                row = {
                                    "type": "rate_scaling_gillespie",
                                    "model": model_name,
                                    "algorithm": "gillespie",
                                    "start_state": state,
                                    "branch_length": t,
                                    "substitution_rate": mu,
                                    "mu": mu,
                                    "replicates": R,
                                    "seed": base_seed,
                                    "passed": result["passed"],
                                    "max_abs_diff": result["max_abs_diff"],
                                    "threshold": result["threshold"],
                                    "worst_state": result["worst_state"],
                                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                }
                                write_jsonl(jsonl_path, row)
                                all_results.append(row)

                                if args.verbose:
                                    tag = _format_pass_fail(result["passed"])
                                    print(
                                        f"  [{tag}] {model_name}/gillespie rate_scale "
                                        f"t={t} mu={mu} state={state} "
                                        f"diff={result['max_abs_diff']:.6f}"
                                    )

                    # Empirical-vs-empirical check (skip mu=1.0 where both paths are identical)
                    num_states = min(RATE_SCALING_GILLESPIE_STATES, K)
                    for t in RATE_SCALING_T:
                        for mu in RATE_SCALING_MU:
                            if mu == 1.0:
                                continue
                            for state in range(num_states):
                                result = check_rate_scaling_empirical(
                                    model, configs["gillespie"], state,
                                    t, mu, R, delta, base_seed,
                                )
                                row = {
                                    "type": "rate_scaling_empirical",
                                    "model": model_name,
                                    "algorithm": "gillespie",
                                    "start_state": state,
                                    "branch_length": t,
                                    "substitution_rate": mu,
                                    "mu": mu,
                                    "replicates": R,
                                    "seed": base_seed,
                                    "passed": result["passed"],
                                    "max_abs_diff": result["max_abs_diff"],
                                    "threshold": result["threshold"],
                                    "worst_state": result["worst_state"],
                                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                }
                                write_jsonl(jsonl_path, row)
                                all_results.append(row)

                                if args.verbose:
                                    tag = _format_pass_fail(result["passed"])
                                    print(
                                        f"  [{tag}] {model_name}/gillespie rate_scale_emp "
                                        f"t={t} mu={mu} state={state} "
                                        f"diff={result['max_abs_diff']:.6f}"
                                    )

        # ---- L>1 multisite smoke checks ----
        R_multi = min(R, MULTISITE_MAX_REPLICATES)
        L = 10
        start_states = [i % K for i in range(L)]

        if "gillespie" in algorithms:
            for t in [0.5, 1.0]:
                result = check_multisite_gillespie(
                    model, configs["gillespie"], start_states,
                    t, R_multi, delta, base_seed,
                )
                row = {
                    "type": "multisite_gillespie",
                    "model": model_name,
                    "algorithm": "gillespie",
                    "start_state": -1,
                    "branch_length": t,
                    "substitution_rate": 1.0,
                    "num_sites": L,
                    "replicates": R_multi,
                    "seed": base_seed,
                    "passed": result["passed"],
                    "epsilon": result["epsilon"],
                    "max_abs_error": result["max_abs_error"],
                    "worst_site": result["worst_site"],
                    "worst_site_start_state": result["worst_site_start_state"],
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
                write_jsonl(jsonl_path, row)
                all_results.append(row)

                if args.verbose:
                    tag = _format_pass_fail(result["passed"])
                    print(
                        f"  [{tag}] {model_name}/gillespie multisite L={L} "
                        f"t={t} R={R_multi} err={result['max_abs_error']:.6f} "
                        f"eps={result['epsilon']:.6f}"
                    )

        if "matrix" in algorithms:
            for t in [0.5, 1.0]:
                result = check_multisite_matrix(
                    model, configs["matrix"], start_states,
                    t, R_multi, delta, base_seed,
                )
                row = {
                    "type": "multisite_matrix",
                    "model": model_name,
                    "algorithm": "matrix",
                    "start_state": -1,
                    "branch_length": t,
                    "substitution_rate": 1.0,
                    "num_sites": L,
                    "replicates": R_multi,
                    "seed": base_seed,
                    "passed": result["passed"],
                    "epsilon": result["epsilon"],
                    "max_abs_error": result["max_abs_error"],
                    "worst_site": result["worst_site"],
                    "worst_site_start_state": result["worst_site_start_state"],
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
                write_jsonl(jsonl_path, row)
                all_results.append(row)

                if args.verbose:
                    tag = _format_pass_fail(result["passed"])
                    print(
                        f"  [{tag}] {model_name}/matrix multisite L={L} "
                        f"t={t} R={R_multi} err={result['max_abs_error']:.6f} "
                        f"eps={result['epsilon']:.6f}"
                    )

        # ---- Discrete-gamma rate variation (Section 4.6) ----
        if args.include_gamma:
            for algo in algorithms:
                for alpha in GAMMA_ALPHAS:
                    for t in T_GRID:
                        for state in range(K):
                            rng = make_condition_rng(
                                base_seed, model_name,
                                f"{algo}_gamma_a{alpha:.1f}_k{GAMMA_CATEGORIES}",
                                state, t,
                            )

                            if algo == "matrix":
                                counts = run_gamma_row_test_matrix(
                                    model, configs[algo], state, t,
                                    alpha, GAMMA_CATEGORIES, R, rng,
                                )
                            else:
                                counts = run_gamma_row_test_gillespie(
                                    model, configs[algo], state, t,
                                    alpha, GAMMA_CATEGORIES, R, rng,
                                )

                            result = check_gamma_row_vs_mixture(
                                counts, model, state, t,
                                alpha, GAMMA_CATEGORIES, delta,
                            )
                            row = {
                                "type": "gamma_row_test",
                                "model": model_name,
                                "algorithm": algo,
                                "start_state": state,
                                "branch_length": t,
                                "gamma_alpha": alpha,
                                "gamma_categories": GAMMA_CATEGORIES,
                                "replicates": R,
                                "seed": base_seed,
                                "passed": result["passed"],
                                "epsilon": result["epsilon"],
                                "max_abs_error": result["max_abs_error"],
                                "worst_state": result["worst_state"],
                                "p_hat": result["p_hat"],
                                "p_analytical": result["p_analytical"],
                                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            }
                            write_jsonl(jsonl_path, row)
                            all_results.append(row)

                            if args.verbose:
                                tag = _format_pass_fail(result["passed"])
                                print(
                                    f"  [{tag}] {model_name}/{algo} gamma "
                                    f"alpha={alpha} t={t} state={state} "
                                    f"err={result['max_abs_error']:.6f} "
                                    f"eps={result['epsilon']:.6f}"
                                )

    # ---- Summary ----
    print_summary(all_results, args.tier, R, delta)
    if args.include_gamma:
        print_gamma_summary(all_results, args.tier, R, delta)
    print(f"\nDetailed results: {jsonl_path}")

    n_failed = sum(1 for r in all_results if not r.get("passed", False))
    return 1 if n_failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
