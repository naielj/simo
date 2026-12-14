"""Pytest smoke tests for discrete-gamma validation harness functions.

Imports key functions from validation/substitution_row_test.py via importlib
and runs a minimal gamma mixture test (JC69, matrix, alpha=1.0, one t).
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Import helpers from the validation harness (not a package -- use importlib)
# ---------------------------------------------------------------------------
_VALIDATION_DIR = Path(__file__).resolve().parent.parent.parent / "validation"
_PROJECT_SRC = Path(__file__).resolve().parent.parent.parent / "src"

if str(_PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(_PROJECT_SRC))

_harness_path = _VALIDATION_DIR / "substitution_row_test.py"
_spec = importlib.util.spec_from_file_location(
    "substitution_row_test", _harness_path,
)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Cannot load validation harness from {_harness_path}")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

gamma_mixture_matrix = _mod.gamma_mixture_matrix
run_gamma_row_test_matrix = _mod.run_gamma_row_test_matrix
check_gamma_row_vs_mixture = _mod.check_gamma_row_vs_mixture
hoeffding_epsilon = _mod.hoeffding_epsilon
_make_config = _mod._make_config
make_condition_rng = _mod.make_condition_rng

from simo.models.registry import load_model
import simo.models  # noqa: F401 -- triggers @register_model decorators
from simo.rate_variation import GammaRateVariation


# ===================================================================== #
#  gamma_mixture_matrix sanity checks                                    #
# ===================================================================== #


class TestGammaMixtureMatrix:
    """Verify the analytical P_mix(t) computation."""

    def test_rows_sum_to_one(self) -> None:
        """Each row of P_mix must be a valid probability distribution."""
        model = load_model("jc")
        P_mix = gamma_mixture_matrix(model, t=1.0, gamma_alpha=1.0, gamma_categories=4)
        row_sums = P_mix.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-12)

    def test_all_non_negative(self) -> None:
        model = load_model("jc")
        P_mix = gamma_mixture_matrix(model, t=0.5, gamma_alpha=0.5, gamma_categories=4)
        assert np.all(P_mix >= 0.0)

    def test_identity_at_t_zero(self) -> None:
        """P_mix(0) should be the identity matrix regardless of gamma params."""
        model = load_model("jc")
        P_mix = gamma_mixture_matrix(model, t=0.0, gamma_alpha=1.0, gamma_categories=4)
        np.testing.assert_allclose(P_mix, np.eye(model.alphabet_size), atol=1e-12)

    def test_k1_equals_no_gamma(self) -> None:
        """With k=1 (single category, rate=1.0), P_mix == P(t)."""
        model = load_model("jc")
        t = 1.0
        P_mix = gamma_mixture_matrix(model, t=t, gamma_alpha=1.0, gamma_categories=1)
        P_t = model.transition_probability(t)
        np.testing.assert_allclose(P_mix, P_t, atol=1e-12)

    def test_differs_from_uniform_rate(self) -> None:
        """P_mix(t) with gamma should differ from P(t) at moderate alpha."""
        model = load_model("jc")
        t = 1.0
        P_mix = gamma_mixture_matrix(model, t=t, gamma_alpha=0.5, gamma_categories=4)
        P_t = model.transition_probability(t)
        # Low alpha (high rate variation) produces measurable differences
        assert not np.allclose(P_mix, P_t, atol=1e-4)


# ===================================================================== #
#  Smoke test: matrix gamma row test                                     #
# ===================================================================== #


@pytest.mark.statistical
class TestGammaRowTestSmoke:
    """Minimal gamma row-test: JC69, matrix, alpha=1.0, t=1.0, state=0."""

    R = 5_000
    # Relaxed vs production HOEFFDING_DELTA=1e-6 to keep CI fast with low R
    DELTA = 1e-4

    def test_jc_matrix_gamma_passes_hoeffding(self) -> None:
        model = load_model("jc")
        config = _make_config("dna", "jc", "matrix")
        rng = make_condition_rng(42, "jc", "matrix_gamma_a1.0_k4", 0, 1.0)

        counts = run_gamma_row_test_matrix(
            model, config, start_state=0, branch_length=1.0,
            gamma_alpha=1.0, gamma_categories=4, R=self.R, rng=rng,
        )

        result = check_gamma_row_vs_mixture(
            counts, model, start_state=0, branch_length=1.0,
            gamma_alpha=1.0, gamma_categories=4, delta=self.DELTA,
        )

        assert result["passed"], (
            f"max_abs_error={result['max_abs_error']:.6f} > "
            f"epsilon={result['epsilon']:.6f}"
        )


# ===================================================================== #
#  GammaRateVariation category mean normalization                        #
# ===================================================================== #


class TestGammaCategoryMeans:
    """Verify that category means average to 1.0."""

    @pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0])
    def test_mean_equals_one(self, alpha: float) -> None:
        gamma_model = GammaRateVariation(alpha, k=4)
        rates = gamma_model.get_rate_categories()
        np.testing.assert_allclose(np.mean(rates), 1.0, atol=1e-6)
