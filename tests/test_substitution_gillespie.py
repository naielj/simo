import numpy as np
from simo.substitution import SubstitutionEvolver
from simo.config import SimulationConfig
from simo.models.registry import load_model

def test_gillespie_no_length_change():
    cfg = SimulationConfig(sequence_type='protein',
                           enable_substitutions=True)
    model = load_model("jtt")
    ev  = SubstitutionEvolver(model, cfg, np.random.default_rng(42))
    seq = [0]*100        # poly-A
    evolved = ev.evolve_branch_substitutions_gillespie(seq, 1.0)
    assert len(evolved) == len(seq)

def test_gillespie_respects_zero_branch():
    cfg = SimulationConfig(sequence_type='protein',
                           enable_substitutions=True)
    model = load_model("jtt")
    ev  = SubstitutionEvolver(model, cfg, np.random.default_rng(123))
    seq = list(range(20))
    assert ev.evolve_branch_substitutions_gillespie(seq, 0.0) == seq

def test_exit_rate_consistency():
    """One small step: with an ultra-short branch most sites should stay."""
    cfg = SimulationConfig(sequence_type='protein',
                           enable_substitutions=True)
    model = load_model("jtt")
    ev  = SubstitutionEvolver(model, cfg, np.random.default_rng(1))
    seq = list(range(20))
    evolved = ev.evolve_branch_substitutions_gillespie(seq, 1e-4)
    # Expect few (often zero) changes
    assert sum(a != b for a, b in zip(seq, evolved)) <= 2
