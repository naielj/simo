# tests/test_substitution_gillespie_stats.py
import numpy as np
import pytest
from simo.substitution import SubstitutionEvolver
from simo.config import SimulationConfig
from simo.models.registry import load_model

# ---------- helpers ---------- #
def hamming_distance(a, b):
    """Number of positions where two integer sequences differ."""
    return sum(x != y for x, y in zip(a, b))

def expected_distance(model, root, t, rate_scalar=1.0):
    """
    Exact expected Hamming distance under the model's CTMC.

    For a site starting in state s, the probability it differs from the root
    after time t is 1 - P(t)[s, s], where P is the model's transition-probability
    matrix; summing over the actual root states gives the exact expectation.
    The old L·(1 - e^{-t}) proxy assumes every event changes the state and that
    every state exits at the mean rate 1, which overestimates the distance
    (51.84 vs the exact 49.05 for the seed-7 L=200 root at t=0.3).
    """
    P_t = model.transition_probability(rate_scalar * t)
    root_arr = np.asarray(root)
    return float(np.sum(1.0 - P_t[root_arr, root_arr]))

# ---------- test ---------- #
@pytest.mark.statistical
@pytest.mark.parametrize("L", [50, 200])
@pytest.mark.parametrize("branch_t", [0.3])
def test_gillespie_distance_mean(L, branch_t, rng_seed=7):
    cfg = SimulationConfig(sequence_type="protein", enable_substitutions=True)
    model = load_model("jtt")
    evolver = SubstitutionEvolver(model, cfg, np.random.default_rng(rng_seed))

    reps     = 10_000          # keeps CI jobs < 1 s; bump locally if you like
    root     = np.random.default_rng(rng_seed).integers(0, 20, size=L).tolist()
    dists    = []

    for _ in range(reps):
        leaf = evolver.evolve_branch_substitutions_gillespie(root, branch_t)
        dists.append(hamming_distance(root, leaf))

    sample_mean = np.mean(dists)
    theo_mean   = expected_distance(model, root, branch_t, rate_scalar=evolver.substitution_rate)

    # 3×sd/sqrt(n) ≈ 99.7 % confidence interval
    stderr = np.std(dists, ddof=1) / np.sqrt(reps)
    assert abs(sample_mean - theo_mean) < 3 * stderr, (
        f"mean {sample_mean:.2f} deviates from expectation {theo_mean:.2f}"
    )
