"""Prerequisite validation for CLI flags.

Detects when a user explicitly passes a dependent flag (e.g. --gamma-alpha)
without its enabling flag (e.g. --enable-substitution-rate-variation) and
raises a clear UsageError. Only flags passed on the command line are checked;
defaults and preset values are ignored.
"""

from typing import Any

import click

# Maps each dependent parameter to the prerequisite flags it requires.
# All listed prerequisites must be truthy for the dependent flag to be valid.
PREREQUISITES: dict[str, list[str]] = {
    "substitution_rate": ["enable_substitutions"],
    "substitution_model": ["enable_substitutions"],
    "substitution_algorithm": ["enable_substitutions"],
    "enable_substitution_rate_variation": ["enable_substitutions"],
    "gamma_alpha": ["enable_substitutions", "enable_substitution_rate_variation"],
    "gamma_categories": [
        "enable_substitutions",
        "enable_substitution_rate_variation",
    ],
}


def _to_cli_flag(param_name: str) -> str:
    """Convert a Click parameter name to its CLI flag form.

    Args:
        param_name: Underscore-separated parameter name (e.g. "gamma_alpha").

    Returns:
        Dashed CLI flag with leading ``--`` (e.g. "--gamma-alpha").
    """
    return f"--{param_name.replace('_', '-')}"


def check_prerequisites() -> None:
    """Validate that explicitly-passed CLI flags have their prerequisites met.

    Uses the current Click context to inspect parameter sources. Only
    parameters with source ``COMMANDLINE`` are checked -- defaults and
    preset values are silently accepted.

    Raises:
        click.UsageError: If a CLI-provided flag is missing a prerequisite.
    """
    ctx = click.get_current_context()
    params: dict[str, Any] = ctx.params

    for param_name, required_flags in PREREQUISITES.items():
        source = ctx.get_parameter_source(param_name)
        if source != click.core.ParameterSource.COMMANDLINE:
            continue

        for req in required_flags:
            if not params.get(req):
                raise click.UsageError(
                    f"{_to_cli_flag(param_name)} requires "
                    f"{_to_cli_flag(req)}"
                )
