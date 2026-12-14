"""Command-line interface for SIMO sequence evolution simulator.

Entry point for the 'simo' command. Uses click for argument parsing with
subcommands: 'run' for simulations, 'demo' for quick demonstrations, and
'presets' for listing available preset configurations.
"""

import datetime
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Union

import click

from simo.cli_callbacks import validate_all
from simo.cli_validation import check_prerequisites
from simo.cli_options import (
    core_options,
    indel_options,
    logging_options,
    output_options,
    rate_variation_options,
    substitution_options,
)
from simo.cli_presets import (
    PresetError,
    get_preset_description,
    list_presets,
    load_preset,
)
from simo.config import SimulationConfig
from simo.io_mode import OutputMode
from simo.logsetup import configure_logging
from simo.msa import MSA
from simo.output_manager import FileOutputManager
from simo.simulation_runner import SimulationRunner
from simo.simulator import Simulator

logger = logging.getLogger(__name__)

# Demo configuration constants
DEMO_TREE = "((Human:0.1,Chimp:0.12):0.08,(Mouse:0.25,Rat:0.22):0.15);"
DEMO_ROOT_LENGTH = 50
DEMO_SEED = 42
DEMO_INSERTION_RATE = 0.05
DEMO_DELETION_RATE = 0.05


def run_simulations_and_save(
    simulator: Simulator,
    n_sims: int = 1,
    output_path: Optional[Union[str, Path]] = None,
    output_mode: OutputMode = OutputMode.SPLIT,
    return_results: Optional[bool] = None,
    output_filename: Optional[str] = None,
) -> List[MSA]:
    """Run simulations and optionally save results to files.

    Args:
        simulator: Simulator instance
        n_sims: Number of simulations to run
        output_path: Optional directory to save MSA files
        output_mode: How to handle file output (SPLIT, AGGREGATE, or NONE)
        return_results: Control memory behavior
        output_filename: Optional custom filename for aggregate mode output

    Returns:
        List of MSA objects (empty if return_results=False or auto-detected as False)
    """
    if n_sims < 1:
        raise ValueError(f"n_sims must be a positive integer, got {n_sims}")

    runner = SimulationRunner(simulator)

    output_manager = None
    if output_path and output_mode != OutputMode.NONE:
        output_manager = FileOutputManager(
            Path(output_path), output_mode, output_filename=output_filename
        )
        output_manager.setup_output_directory()

    should_return = (
        return_results
        if return_results is not None
        else (output_mode == OutputMode.NONE or output_path is None)
    )

    try:
        results = []
        for i in range(n_sims):
            msa = runner.run_single_simulation(i)

            if output_manager:
                root_seq = getattr(simulator, "root_sequence", None) or getattr(
                    simulator, "root_sequence_substitutions", None
                )
                output_manager.write_simulation_result(
                    msa, i, simulator.config, root_seq
                )

            if should_return:
                results.append(msa)

            progress_interval = (
                min(100, max(1, n_sims // 10)) if n_sims >= 20 else n_sims
            )
            if (i + 1) % progress_interval == 0 or (i + 1) == n_sims:
                logger.info(
                    "run_progress completed=%d total=%d (%.1f%%)",
                    i + 1,
                    n_sims,
                    100.0 * (i + 1) / n_sims,
                )

        return results

    except Exception:
        if output_manager:
            output_manager.cleanup_partial_outputs()
        raise


def setup_logging_and_get_logger(loglevel: str) -> logging.Logger:
    """Set up logging configuration and return logger instance."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = f"logs/simo_{timestamp}.log"
    configure_logging(level=loglevel, to_file=True, file_path=log_file)
    return logging.getLogger(__name__)


def build_config(params: dict) -> SimulationConfig:
    """Build SimulationConfig from CLI parameters.

    Args:
        params: Dictionary of CLI parameters (click converts hyphens to underscores)

    Returns:
        Configured SimulationConfig instance
    """
    return SimulationConfig(
        insertion_rate=params["insertion_rate"],
        deletion_rate=params["deletion_rate"],
        zipf_alpha=params["zipfalpha"],
        truncation=params["truncate"],
        tree=params["tree"],
        random_seed=params["seed"],
        root_length=params["root"],
        sequence_type=params["sequence_type"],
        enable_substitutions=params["enable_substitutions"],
        substitution_rate=params["substitution_rate"],
        substitution_model=params["substitution_model"],
        substitution_algorithm=params["substitution_algorithm"],
        save_root=params["save_root"],
        unalign=params["unalign"],
        enable_substitution_rate_variation=params["enable_substitution_rate_variation"],
        gamma_alpha=params["gamma_alpha"],
        gamma_categories=params["gamma_categories"],
    )


def run_cli_simulation(config: SimulationConfig, params: dict) -> None:
    """Execute the simulation with given configuration and parameters."""
    output_path = params.get("outputpath")
    output_mode_str = params.get("output_mode", "split")
    output_mode = OutputMode(output_mode_str)

    if output_path:
        output_dir = Path(output_path).resolve()
        os.makedirs(output_dir, exist_ok=True)
        logger.info("Using output directory: %s", output_dir)
    else:
        output_dir = None
        logger.info("No output path provided, results will not be saved to file")

    logger.info(
        "run_start seed=%s numsims=%d tree=%s root_len=%d ins=%g del=%g substitutions=%s",
        params["seed"] if params["seed"] is not None else "auto",
        params["numsims"],
        params["tree"],
        params["root"],
        params["insertion_rate"],
        params["deletion_rate"],
        "on" if params["enable_substitutions"] else "off",
    )

    simulator = Simulator(config)
    start_time = time.perf_counter()

    run_simulations_and_save(
        simulator,
        params["numsims"],
        output_dir,
        output_mode,
        output_filename=params.get("output_filename"),
    )

    end_time = time.perf_counter()
    logger.info(
        "run_complete n_sims=%d elapsed_sec=%.2f avg_sec=%.3f",
        params["numsims"],
        end_time - start_time,
        (end_time - start_time) / params["numsims"],
    )


class PresetAwareContext(click.Context):
    """Custom context that applies preset defaults before command execution."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._preset_applied = False

    def apply_preset(self, preset_name: str) -> None:
        """Load and apply preset defaults to this context."""
        if self._preset_applied:
            return
        preset_values = load_preset(preset_name)
        if self.default_map is None:
            self.default_map = {}
        # Preset values are defaults; CLI args take precedence
        for key, value in preset_values.items():
            if key not in self.default_map:
                self.default_map[key] = value
        self._preset_applied = True


@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx: click.Context) -> None:
    """SIMO - Phylogenetic Sequence Evolution Simulator.

    Simulates sequence evolution along phylogenetic trees with indels
    and optional amino acid/nucleotide substitutions.

    \b
    Commands:
      run      Run sequence evolution simulation (full options)
      demo     Run a quick demonstration with preset parameters
      presets  List available presets

    \b
    Examples:
      simo run --tree "(A:0.5,B:0.5);" --root 100
      simo run --preset quick
      simo run --preset indels --numsims 50
      simo demo
      simo presets
    """
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


def preset_callback(
    ctx: click.Context, param: click.Parameter, value: Optional[str]
) -> Optional[str]:
    """Callback to apply preset defaults when --preset is specified."""
    if value is not None:
        try:
            preset_values = load_preset(value)
            if ctx.default_map is None:
                ctx.default_map = {}
            # Preset values become defaults; explicit CLI args override them
            for key, val in preset_values.items():
                if key not in ctx.default_map:
                    ctx.default_map[key] = val
        except PresetError as e:
            raise click.BadParameter(str(e)) from e
    return value


@cli.command()
@click.option(
    "--preset",
    type=str,
    default=None,
    is_eager=True,
    expose_value=False,
    callback=preset_callback,
    help="Load preset configuration (use 'simo presets' to list available).",
)
@core_options
@indel_options
@substitution_options
@rate_variation_options
@output_options
@logging_options
def run(**kwargs) -> None:
    """Run sequence evolution simulation.

    Simulates sequence evolution along phylogenetic trees with indels
    and optional amino acid/nucleotide substitutions.

    \b
    Examples:
      simo run --tree "(A:0.5,B:0.5);" --root 100
      simo run --preset quick
      simo run --preset indels --numsims 50 --outputpath ./results
    """
    # Set up logging first
    log = setup_logging_and_get_logger(kwargs["loglevel"])

    # Check prerequisite flags before semantic validation
    check_prerequisites()

    # Run validations and collect warnings
    try:
        warnings = validate_all(kwargs)
    except click.UsageError:
        raise

    for warning in warnings:
        log.warning(warning)

    # Build config (this also validates via SimulationConfig._validate_config)
    try:
        config = build_config(kwargs)
    except ValueError as e:
        raise click.UsageError(str(e)) from e

    run_cli_simulation(config, kwargs)


@cli.command()
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, writable=True),
    help="Write alignment to file instead of stdout.",
)
@click.option(
    "-q",
    "--quiet",
    is_flag=True,
    help="Suppress intro text, only show alignment.",
)
def demo(output: Optional[str], quiet: bool) -> None:
    """Run a quick demonstration with preset parameters.

    Simulates protein sequence evolution on a small mammalian tree
    with substitutions (JTT model) and indels. Results are printed
    to stdout unless an output file is specified.

    \b
    Examples:
      simo demo              # Print alignment to stdout
      simo demo -q           # Print alignment only (no intro)
      simo demo -o demo.fasta  # Write to file
    """
    # Configure minimal logging (suppress unless there's an error)
    logging.basicConfig(level=logging.ERROR, stream=sys.stderr)

    config = SimulationConfig(
        tree=DEMO_TREE,
        root_length=DEMO_ROOT_LENGTH,
        random_seed=DEMO_SEED,
        insertion_rate=DEMO_INSERTION_RATE,
        deletion_rate=DEMO_DELETION_RATE,
        sequence_type="protein",
        enable_substitutions=True,
        substitution_model="jtt",
        substitution_algorithm="matrix",
    )

    simulator = Simulator(config)
    msa = simulator.run_simulation()

    if output:
        # Write to file
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            for taxon, sequence in msa.alignments.items():
                f.write(f">{taxon}\n")
                f.write("".join(sequence) + "\n")
        if not quiet:
            click.echo(f"Demo alignment written to: {output}")
    else:
        # Print to stdout
        if not quiet:
            click.echo("SIMO Demo - Mammalian protein evolution simulation")
            click.echo(f"Tree: {DEMO_TREE}")
            click.echo(f"Root length: {DEMO_ROOT_LENGTH} amino acids")
            click.echo(f"Model: JTT with indels (seed={DEMO_SEED})")
            click.echo("-" * 50)
        for taxon, sequence in msa.alignments.items():
            click.echo(f">{taxon}")
            click.echo("".join(sequence))


@cli.command("presets")
def presets_cmd() -> None:
    """List available simulation presets.

    Presets provide pre-configured parameter sets for common simulation
    scenarios. Use with 'simo run --preset <name>'.

    \b
    Examples:
      simo presets
      simo run --preset quick
    """
    available = list_presets()
    if not available:
        click.echo("No presets available.")
        return

    click.echo("Available presets:")
    click.echo("")
    for name in available:
        desc = get_preset_description(name)
        if desc:
            click.echo(f"  {name:20s} {desc}")
        else:
            click.echo(f"  {name}")
    click.echo("")
    click.echo("Usage: simo run --preset <name> [additional options...]")


def main() -> None:
    """Entry point for backward compatibility."""
    cli()


if __name__ == "__main__":
    cli()
