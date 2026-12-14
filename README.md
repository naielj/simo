# SIMO: Phylogenetic Sequence Simulator

[![Tests](https://github.com/naielj/simo/actions/workflows/test.yml/badge.svg)](https://github.com/naielj/simo/actions/workflows/test.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPL%203.0-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

SIMO simulates the evolution of protein and DNA sequences along a phylogenetic tree and writes the result as a multiple sequence alignment (MSA). It models insertions and deletions as well as substitutions, so the alignments it produces carry a known, true indel history.

## Why SIMO?

Many sequence simulators model substitutions only, but real evolution also involves insertions and deletions, which strongly affect alignment quality and phylogenetic inference. SIMO provides:

- Stochastic indel simulation using the Gillespie algorithm
- Pluggable substitution models (JTT, WAG, LG for protein; JC for DNA)
- Integer-based position tracking, so homology between sites is exact
- Optional gamma rate variation across sites
- FASTA output, either one file per simulation or aggregated

## Quick Start

```bash
git clone https://github.com/naielj/simo.git && cd simo
uv sync

# Quick demo
uv run simo demo

# List available presets
uv run simo presets

# Run with a preset
uv run simo run --preset quick --outputpath ./results

# Or specify the tree and parameters directly
uv run simo run --tree "(A:0.1,B:0.1);" --root 500 --outputpath ./results

# With amino acid substitutions (JTT model)
uv run simo run --preset subs-matrix --outputpath ./results
```

Each run writes FASTA-formatted MSAs to the output directory.

## Use Cases

- Testing phylogenetic methods on datasets with a known evolutionary history
- Evaluating multiple sequence alignment tools on alignments with realistic indel patterns
- Generating benchmark data for new methods

## Installation

Requires Python 3.10 or later. [uv](https://docs.astral.sh/uv/) is the supported way to install and run SIMO:

```bash
git clone https://github.com/naielj/simo.git
cd simo
uv sync
uv run simo --help
```

With pip:

```bash
git clone https://github.com/naielj/simo.git
cd simo
pip install -e .
```

## Documentation

### User guides

- [CLI Reference](docs/cli_reference.md): the command-line interface
- [Examples](docs/examples.md): usage examples and workflows

### Technical documentation

- [Architecture](docs/architecture.md): system design and core components
- [Three-Phase Specification](docs/three-phase-spec.md): the correctness contract of the default pipeline
- [Three-Phase Flow Diagram](docs/three-phase-flow-diagram.md): visual walkthrough of the simulation pipeline
- [Mathematical Foundation](docs/mathematical_foundation.md): algorithms and statistical models
- [Alignment Algorithm](docs/alignment_algorithm.md): position tracking and MSA generation
- [Substitution Models](docs/substitution_models.md): model architecture and how to add a model
- [Rate Variation Mechanics](docs/rate_variation_mechanics.md): gamma rate variation

### Validation

Standalone harnesses in `validation/` check SIMO's internal correctness: per-row substitution distribution tests, indel invariants, and end-to-end three-phase invariants. Run any of them with `--help` for options.

## Quick Examples

```bash
# Generate 100 MSAs from a 4-taxon tree
uv run simo run \
  --tree "((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);" \
  --root 1000 --numsims 100 --outputpath ./study

# High indel rate simulation
uv run simo run \
  --tree "(A:0.2,B:0.2);" --root 500 \
  --insertion-rate 0.5 --deletion-rate 0.3 \
  --outputpath ./high_indel_study
```

### Three-phase workflow

The default pipeline runs in three phases:

- Phase 1, indels: `IndelPhase` (`src/simo/phases/indel_phase.py`) evolves the tree with Gillespie-driven insertions and deletions and builds the aligned placeholder matrix.
- Phase 2, substitutions: `SubstitutionPhase` (`src/simo/phases/substitution_phase.py`) generates sequences consistent with the indel alignment, with optional gamma rate variation.
- Phase 3, merge: `SequenceMerger` (`src/simo/merger.py`) combines placeholders and substitutions into the final MSA.

`Simulator` runs a single simulation; `SimulationRunner` handles batches, progress logging, and error recovery.

### Python API

```python
from simo.config import SimulationConfig
from simo.simulation_runner import SimulationRunner
from simo.simulator import Simulator

config = SimulationConfig(
    tree="(A:0.1,B:0.1);",
    root_length=500,
    insertion_rate=0.2,
    random_seed=42,
)
runner = SimulationRunner(Simulator(config))
msa = runner.run_single_simulation(0)
```

## Output

SIMO writes FASTA-formatted MSAs with gaps marking indels:

```fasta
>A
MKTLR-NESAQIK--GDVW
>B
MKT---NESAQIKLLGDVW
>C
MKTLR-NESAQIK--GDVW
>D
MKTLRNNE--QIKLLGDVW
```

## Performance

Runtime grows with taxon count, sequence length, and indel intensity. Memory grows roughly linearly with the total number of positions created across the tree. Indel-heavy runs are dominated by position bookkeeping; matrix substitution cost grows with alignment length and taxon count. Benchmark numbers will be published once the benchmark suite is in place.

## Getting Help

- Documentation: the [docs/](docs/) directory
- Bugs and questions: [GitHub Issues](https://github.com/naielj/simo/issues)

## Citation

If you use SIMO in your research, please cite:

```bibtex
@software{simo,
  title={SIMO: A Phylogenetic Sequence Simulator},
  author={Jabareen, Naiel},
  year={2024},
  url={https://github.com/naielj/simo}
}
```

## License

SIMO is licensed under the GPL-3.0 License. See [LICENSE](LICENSE).
