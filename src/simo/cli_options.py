"""Reusable click option decorators grouped by concern.

Each decorator applies a related set of CLI options to a click command.
"""

from functools import wraps
from typing import Any, Callable

import click

from simo.io_mode import OutputMode


def core_options(f: Callable[..., Any]) -> Callable[..., Any]:
    """Core simulation parameters."""

    @click.option(
        "--root",
        type=click.IntRange(1, 1_000_000),
        default=100,
        show_default=True,
        help="Root sequence length.",
    )
    @click.option(
        "--tree",
        type=str,
        default="(A:0.5,B:0.5);",
        show_default=True,
        help="Newick tree string or path to tree file.",
    )
    @click.option(
        "--numsims",
        type=click.IntRange(1),
        default=1,
        show_default=True,
        help="Number of simulations to run.",
    )
    @click.option(
        "--seed",
        type=click.IntRange(0, 2**31 - 1),
        default=None,
        help="Random seed for reproducibility.",
    )
    @wraps(f)
    def wrapper(*args, **kwargs):
        return f(*args, **kwargs)

    return wrapper


def indel_options(f: Callable[..., Any]) -> Callable[..., Any]:
    """Insertion/deletion parameters."""

    @click.option(
        "--insertion-rate",
        type=click.FloatRange(0.0, 1000.0),
        default=0.1,
        show_default=True,
        help="Per-site insertion rate per unit branch length.",
    )
    @click.option(
        "--deletion-rate",
        type=click.FloatRange(0.0, 1000.0),
        default=0.1,
        show_default=True,
        help="Per-site deletion rate per unit branch length.",
    )
    @click.option(
        "--zipfalpha",
        type=click.FloatRange(1.01, 10.0),
        default=1.7,
        show_default=True,
        help="Zipf distribution alpha parameter for indel sizes.",
    )
    @click.option(
        "--truncate",
        type=click.IntRange(1, 10000),
        default=50,
        show_default=True,
        help="Truncate Zipf distribution at this value.",
    )
    @wraps(f)
    def wrapper(*args, **kwargs):
        return f(*args, **kwargs)

    return wrapper


def substitution_options(f: Callable[..., Any]) -> Callable[..., Any]:
    """Substitution model parameters."""

    @click.option(
        "--sequence-type",
        type=click.Choice(["string", "protein", "dna"], case_sensitive=False),
        default="string",
        show_default=True,
        help="Type of sequences to simulate.",
    )
    @click.option(
        "--enable-substitutions",
        is_flag=True,
        default=False,
        help="Enable amino acid/nucleotide substitutions.",
    )
    @click.option(
        "--substitution-algorithm",
        type=click.Choice(["matrix", "gillespie"], case_sensitive=False),
        default="matrix",
        show_default=True,
        help="Substitution algorithm: 'matrix' = P(t)=exp(Qt), 'gillespie' = CTMC events.",
    )
    @click.option(
        "--substitution-rate",
        type=click.FloatRange(0.0, 1000.0),
        default=1.0,
        show_default=True,
        help="Rate of substitutions.",
    )
    @click.option(
        "--substitution-model",
        type=str,
        default="jtt",
        show_default=True,
        help="Substitution model (jtt, lg, wag for protein; jc for DNA).",
    )
    @wraps(f)
    def wrapper(*args, **kwargs):
        return f(*args, **kwargs)

    return wrapper


def rate_variation_options(f: Callable[..., Any]) -> Callable[..., Any]:
    """Gamma-distributed rate variation parameters."""

    @click.option(
        "--enable-substitution-rate-variation",
        is_flag=True,
        default=False,
        help="Enable gamma-distributed rate variation (requires --enable-substitutions).",
    )
    @click.option(
        "--gamma-alpha",
        type=click.FloatRange(0.01, 100.0),
        default=0.5,
        show_default=True,
        help="Gamma shape parameter for rate variation.",
    )
    @click.option(
        "--gamma-categories",
        type=click.IntRange(1, 20),
        default=4,
        show_default=True,
        help="Number of discrete gamma rate categories.",
    )
    @wraps(f)
    def wrapper(*args, **kwargs):
        return f(*args, **kwargs)

    return wrapper


def output_options(f: Callable[..., Any]) -> Callable[..., Any]:
    """Output and file handling parameters."""

    @click.option(
        "--outputpath",
        type=click.Path(file_okay=False, writable=True),
        default=None,
        help="Directory to write alignment output.",
    )
    @click.option(
        "--output-mode",
        type=click.Choice([m.value for m in OutputMode], case_sensitive=False),
        default=OutputMode.SPLIT.value,
        show_default=True,
        help="Output mode: split (one file per sim), aggregate (single file), none (memory only).",
    )
    @click.option(
        "--output-filename",
        type=str,
        default=None,
        help="Custom filename for aggregate output mode.",
    )
    @click.option(
        "--save-root",
        is_flag=True,
        default=False,
        help="Include root sequence in output files.",
    )
    @click.option(
        "--unalign",
        is_flag=True,
        default=False,
        help="Remove gap characters from output (save unaligned sequences).",
    )
    @wraps(f)
    def wrapper(*args, **kwargs):
        return f(*args, **kwargs)

    return wrapper


def logging_options(f: Callable[..., Any]) -> Callable[..., Any]:
    """Logging configuration."""

    @click.option(
        "--loglevel",
        type=click.Choice(
            ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], case_sensitive=False
        ),
        default="INFO",
        show_default=True,
        help="Logging level.",
    )
    @wraps(f)
    def wrapper(*args, **kwargs):
        return f(*args, **kwargs)

    return wrapper
