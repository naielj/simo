"""Validation callbacks for CLI argument checking.

Handles cross-option validation that cannot be expressed via click's built-in
type constraints. These replace the CLIValidator class.
"""

from typing import Any

import click

from simo.io_mode import OutputMode

# Model-to-sequence-type mappings
PROTEIN_MODELS = {"jtt", "wag", "lg"}
DNA_MODELS = {"jc"}


def validate_substitution_config(params: dict[str, Any]) -> None:
    """Validate substitution-related parameter combinations.

    Args:
        params: Dictionary of CLI parameters

    Raises:
        click.UsageError: If parameter combinations are invalid
    """
    enable_subs = params.get("enable_substitutions", False)
    model = params.get("substitution_model", "jtt").lower()
    seq_type = params.get("sequence_type", "string")

    if enable_subs:
        if model in PROTEIN_MODELS and seq_type != "protein":
            raise click.UsageError(
                f"Substitution model '{model}' requires --sequence-type protein "
                f"(got '{seq_type}')"
            )
        if model in DNA_MODELS and seq_type != "dna":
            raise click.UsageError(
                f"Substitution model '{model}' requires --sequence-type dna "
                f"(got '{seq_type}')"
            )


def validate_rate_variation_config(params: dict[str, Any]) -> None:
    """Validate rate variation parameter combinations.

    Args:
        params: Dictionary of CLI parameters

    Raises:
        click.UsageError: If rate variation is enabled without substitutions
    """
    enable_rate_var = params.get("enable_substitution_rate_variation", False)
    enable_subs = params.get("enable_substitutions", False)

    if enable_rate_var and not enable_subs:
        raise click.UsageError(
            "--enable-substitution-rate-variation requires --enable-substitutions"
        )


def validate_output_config(params: dict[str, Any]) -> list[str]:
    """Validate output-related configuration and return warnings.

    Args:
        params: Dictionary of CLI parameters

    Returns:
        List of warning messages (non-fatal issues)
    """
    warnings = []
    output_path = params.get("outputpath")
    output_mode = params.get("output_mode", "split")
    save_root = params.get("save_root", False)
    unalign = params.get("unalign", False)

    # Convert string to enum if needed
    if isinstance(output_mode, str):
        output_mode = OutputMode(output_mode)

    if output_mode == OutputMode.NONE and output_path:
        warnings.append(
            "Output path provided but --output-mode is 'none' - files will not be written"
        )

    if save_root and not output_path:
        warnings.append(
            "--save-root enabled but no --outputpath provided - root sequences will not be saved"
        )

    if unalign and not output_path:
        warnings.append(
            "--unalign enabled but no --outputpath provided - unaligned sequences will not be saved"
        )

    return warnings


def validate_all(params: dict[str, Any]) -> list[str]:
    """Run all validations and return warnings.

    Args:
        params: Dictionary of CLI parameters

    Returns:
        List of warning messages

    Raises:
        click.UsageError: If any validation fails
    """
    # These raise on error
    validate_substitution_config(params)
    validate_rate_variation_config(params)

    # This returns warnings
    return validate_output_config(params)
