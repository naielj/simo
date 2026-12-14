"""Unit tests for the CLI prerequisite-validation framework.

Tests _to_cli_flag(), PREREQUISITES map structure, and check_prerequisites()
using mock Click contexts.
"""

from unittest.mock import MagicMock, patch

import click
import click.core
import pytest

from simo.cli_validation import PREREQUISITES, _to_cli_flag, check_prerequisites


class TestToCliFlag:
    """Test the _to_cli_flag helper."""

    def test_single_word(self):
        assert _to_cli_flag("seed") == "--seed"

    def test_two_words(self):
        assert _to_cli_flag("gamma_alpha") == "--gamma-alpha"

    def test_three_words(self):
        assert _to_cli_flag("enable_substitutions") == "--enable-substitutions"

    def test_long_name(self):
        assert (
            _to_cli_flag("enable_substitution_rate_variation")
            == "--enable-substitution-rate-variation"
        )


class TestPrerequisiteMap:
    """Structural assertions on the PREREQUISITES dict."""

    def test_all_values_are_nonempty_lists(self):
        for param, prereqs in PREREQUISITES.items():
            assert isinstance(prereqs, list), f"{param}: expected list"
            assert len(prereqs) > 0, f"{param}: empty prerequisite list"

    def test_substitution_params_require_enable_substitutions(self):
        for param in ("substitution_rate", "substitution_model", "substitution_algorithm"):
            assert "enable_substitutions" in PREREQUISITES[param]

    def test_rate_variation_requires_enable_substitutions(self):
        assert "enable_substitutions" in PREREQUISITES["enable_substitution_rate_variation"]

    def test_gamma_params_require_both_flags(self):
        for param in ("gamma_alpha", "gamma_categories"):
            prereqs = PREREQUISITES[param]
            assert "enable_substitutions" in prereqs
            assert "enable_substitution_rate_variation" in prereqs

    def test_no_self_references(self):
        for param, prereqs in PREREQUISITES.items():
            assert param not in prereqs


def _make_mock_context(
    params: dict,
    sources: dict[str, click.core.ParameterSource],
) -> MagicMock:
    """Build a mock Click context with given params and parameter sources."""
    ctx = MagicMock(spec=click.Context)
    ctx.params = params
    ctx.get_parameter_source = lambda name: sources.get(
        name, click.core.ParameterSource.DEFAULT
    )
    return ctx


class TestCheckPrerequisites:
    """Test check_prerequisites() with mock contexts."""

    def test_all_defaults_pass(self):
        """No error when every param comes from DEFAULT."""
        params = {
            "substitution_rate": 1.0,
            "substitution_model": "jtt",
            "substitution_algorithm": "matrix",
            "gamma_alpha": 0.5,
            "gamma_categories": 4,
            "enable_substitutions": False,
            "enable_substitution_rate_variation": False,
        }
        sources = {}  # all DEFAULT
        ctx = _make_mock_context(params, sources)

        with patch("simo.cli_validation.click.get_current_context", return_value=ctx):
            check_prerequisites()  # should not raise

    def test_substitution_rate_without_enable_raises(self):
        params = {
            "substitution_rate": 2.5,
            "enable_substitutions": False,
        }
        sources = {"substitution_rate": click.core.ParameterSource.COMMANDLINE}
        ctx = _make_mock_context(params, sources)

        with patch("simo.cli_validation.click.get_current_context", return_value=ctx):
            with pytest.raises(click.UsageError, match="--substitution-rate requires --enable-substitutions"):
                check_prerequisites()

    def test_substitution_model_without_enable_raises(self):
        params = {
            "substitution_model": "lg",
            "enable_substitutions": False,
        }
        sources = {"substitution_model": click.core.ParameterSource.COMMANDLINE}
        ctx = _make_mock_context(params, sources)

        with patch("simo.cli_validation.click.get_current_context", return_value=ctx):
            with pytest.raises(click.UsageError, match="--substitution-model requires --enable-substitutions"):
                check_prerequisites()

    def test_substitution_algorithm_without_enable_raises(self):
        params = {
            "substitution_algorithm": "gillespie",
            "enable_substitutions": False,
        }
        sources = {"substitution_algorithm": click.core.ParameterSource.COMMANDLINE}
        ctx = _make_mock_context(params, sources)

        with patch("simo.cli_validation.click.get_current_context", return_value=ctx):
            with pytest.raises(click.UsageError, match="--substitution-algorithm requires --enable-substitutions"):
                check_prerequisites()

    def test_gamma_alpha_without_rate_variation_raises(self):
        params = {
            "gamma_alpha": 1.0,
            "enable_substitutions": True,
            "enable_substitution_rate_variation": False,
        }
        sources = {"gamma_alpha": click.core.ParameterSource.COMMANDLINE}
        ctx = _make_mock_context(params, sources)

        with patch("simo.cli_validation.click.get_current_context", return_value=ctx):
            with pytest.raises(click.UsageError, match="--gamma-alpha requires --enable-substitution-rate-variation"):
                check_prerequisites()

    def test_gamma_alpha_without_substitutions_raises(self):
        params = {
            "gamma_alpha": 1.0,
            "enable_substitutions": False,
            "enable_substitution_rate_variation": False,
        }
        sources = {"gamma_alpha": click.core.ParameterSource.COMMANDLINE}
        ctx = _make_mock_context(params, sources)

        with patch("simo.cli_validation.click.get_current_context", return_value=ctx):
            with pytest.raises(click.UsageError, match="--gamma-alpha requires --enable-substitutions"):
                check_prerequisites()

    def test_gamma_categories_without_enabling_flags_raises(self):
        params = {
            "gamma_categories": 8,
            "enable_substitutions": False,
            "enable_substitution_rate_variation": False,
        }
        sources = {"gamma_categories": click.core.ParameterSource.COMMANDLINE}
        ctx = _make_mock_context(params, sources)

        with patch("simo.cli_validation.click.get_current_context", return_value=ctx):
            with pytest.raises(click.UsageError, match="--gamma-categories requires --enable-substitutions"):
                check_prerequisites()

    def test_rate_variation_without_substitutions_raises(self):
        params = {
            "enable_substitution_rate_variation": True,
            "enable_substitutions": False,
        }
        sources = {"enable_substitution_rate_variation": click.core.ParameterSource.COMMANDLINE}
        ctx = _make_mock_context(params, sources)

        with patch("simo.cli_validation.click.get_current_context", return_value=ctx):
            with pytest.raises(click.UsageError, match="--enable-substitution-rate-variation requires --enable-substitutions"):
                check_prerequisites()

    def test_rate_variation_with_substitutions_passes(self):
        params = {
            "enable_substitution_rate_variation": True,
            "enable_substitutions": True,
        }
        sources = {"enable_substitution_rate_variation": click.core.ParameterSource.COMMANDLINE}
        ctx = _make_mock_context(params, sources)

        with patch("simo.cli_validation.click.get_current_context", return_value=ctx):
            check_prerequisites()  # should not raise

    def test_gamma_alpha_with_both_flags_passes(self):
        params = {
            "gamma_alpha": 1.0,
            "enable_substitutions": True,
            "enable_substitution_rate_variation": True,
        }
        sources = {"gamma_alpha": click.core.ParameterSource.COMMANDLINE}
        ctx = _make_mock_context(params, sources)

        with patch("simo.cli_validation.click.get_current_context", return_value=ctx):
            check_prerequisites()  # should not raise

    def test_gamma_categories_with_both_flags_passes(self):
        params = {
            "gamma_categories": 8,
            "enable_substitutions": True,
            "enable_substitution_rate_variation": True,
        }
        sources = {"gamma_categories": click.core.ParameterSource.COMMANDLINE}
        ctx = _make_mock_context(params, sources)

        with patch("simo.cli_validation.click.get_current_context", return_value=ctx):
            check_prerequisites()  # should not raise

    def test_default_map_source_does_not_trigger(self):
        """Preset-sourced params (DEFAULT_MAP) should not trigger errors."""
        params = {
            "gamma_alpha": 1.0,
            "enable_substitutions": False,
            "enable_substitution_rate_variation": False,
        }
        sources = {"gamma_alpha": click.core.ParameterSource.DEFAULT_MAP}
        ctx = _make_mock_context(params, sources)

        with patch("simo.cli_validation.click.get_current_context", return_value=ctx):
            check_prerequisites()  # should not raise

    def test_substitution_rate_with_enable_passes(self):
        params = {
            "substitution_rate": 2.5,
            "enable_substitutions": True,
        }
        sources = {"substitution_rate": click.core.ParameterSource.COMMANDLINE}
        ctx = _make_mock_context(params, sources)

        with patch("simo.cli_validation.click.get_current_context", return_value=ctx):
            check_prerequisites()  # should not raise
