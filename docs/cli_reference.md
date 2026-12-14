# CLI Reference

Complete command-line interface documentation for SIMO.

## Command Structure

SIMO uses a subcommand-based CLI:

```bash
simo <command> [OPTIONS]
```

### Available Commands

| Command | Description |
|---------|-------------|
| `simo` | Show help and available commands |
| `simo run` | Run sequence evolution simulation (full options) |
| `simo demo` | Run a quick demonstration with preset parameters |

### Quick Examples

```bash
# Show help
simo --help
simo run --help
simo demo --help

# Quick demo
simo demo              # Print to stdout with intro
simo demo -q           # Quiet mode (FASTA only)
simo demo -o out.fasta # Write to file

# Run simulation
simo run --tree "(A:0.1,B:0.1);" --root 500 --outputpath ./results
```

## Demo Command

The `demo` command runs a quick demonstration with preset parameters:

```bash
simo demo [OPTIONS]
```

### Demo Options

| Option | Description |
|--------|-------------|
| `-o, --output FILE` | Write alignment to file instead of stdout |
| `-q, --quiet` | Suppress intro text, only show alignment |

### Demo Configuration

The demo uses these preset parameters:
- **Tree**: `((Human:0.1,Chimp:0.12):0.08,(Mouse:0.25,Rat:0.22):0.15);`
- **Root length**: 50 amino acids
- **Sequence type**: protein
- **Substitutions**: enabled (JTT model, matrix algorithm)
- **Indel rates**: 0.05 (insertion and deletion)
- **Seed**: 42 (reproducible)

### Demo Examples

```bash
# Print demo alignment with intro text
simo demo

# Quiet mode - just the FASTA
simo demo -q

# Save to file
simo demo -o demo_alignment.fasta

# Save to file, no console output
simo demo -o demo_alignment.fasta -q
```

## Run Command

The `run` command executes simulations with full parameter control:

```bash
simo run [OPTIONS]
```

## Core Arguments

### Required Parameters
- `--tree TREE`: Phylogenetic tree in Newick format or path to tree file
- `--root ROOT`: Length of the ancestral sequence (default: 100)

### Example Trees
```bash
# Simple two-species tree
--tree "(A:0.5,B:0.5);"

# Four-species tree with internal nodes
--tree "((A:0.1,B:0.1):0.2,(C:0.1,D:0.1):0.2);"

# From file
--tree /path/to/tree.nwk
```

## Simulation Parameters

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--insertion-rate` | float | 0.1 | Per-site insertion rate per unit branch length |
| `--deletion-rate` | float | 0.1 | Per-site deletion rate per unit branch length |
| `--zipfalpha` | float | 1.7 | Zipf distribution shape parameter |
| `--truncate` | int | 50 | Maximum indel length |
| `--numsims` | int | 1 | Number of simulation replicates |
| `--seed` | int | random | Random seed for reproducibility |

### Parameter Ranges
- **Branch lengths**: 0.001 - 10.0 (evolutionary time units)
- **Insertion/deletion rates**: 0.0 - 1000.0 (per-site event rate per unit branch length)
- **Zipf alpha**: 1.1 - 5.0 (shape parameter)
- **Root length**: 10 - 1,000,000 (sequence positions)

## Memory and Output Control

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--outputpath` | str | None | Path to write alignment output (optional) |
| `--loglevel` | str | INFO | Set the logging level (INFO shows simulation progress and parameters) |

### Memory Behavior
- **With `--outputpath`**: Memory-efficient mode - MSA files saved, minimal memory usage
- **Without `--outputpath`**: Programmatic mode - MSAs returned in memory for analysis
- Both modes provide identical simulation results, only memory usage differs

## Advanced Features

### Substitution Models

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--sequence-type` | str | string | Sequence type (string, protein, dna) |
| `--enable-substitutions` | flag | False | Enable amino acid substitutions (requires protein type) |
| `--substitution-rate` | float | 1.0 | Rate of substitutions (when enabled) |
| `--substitution-model` | str | jtt | Substitution model (jtt, wag, lg) |
| `--substitution-algorithm` | str | matrix | Substitution algorithm: matrix or gillespie |

### Rate Variation

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--enable-substitution-rate-variation` | flag | False | Enable gamma-distributed rate variation for substitution rates (requires --enable-substitutions) |
| `--gamma-alpha` | float | 0.5 | Gamma shape parameter for rate variation (Yang 1994) |
| `--gamma-categories` | int | 4 | Number of discrete gamma rate categories |

**Note**: Rate variation features are currently experimental and may have issues with certain parameter combinations.

### Output Control

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--output-mode` | str | split | Output format: split (msa_<n>.fasta per simulation), aggregate (append all MSAs to one file), none (memory only) |
| `--save-root` | flag | False | Save root sequence to output files alongside evolved sequences |
| `--unalign` | flag | False | Remove gap characters from output sequences (save unaligned sequences) |

## Usage Examples

All simulation examples use the `simo run` command. For a quick demonstration, use `simo demo` instead.

### Basic Simulations

#### Single Simulation
```bash
# Minimal example
simo run --tree "(A:0.1,B:0.1);" --root 100

# With output files
simo run \
  --tree "(A:0.5,B:0.5);" \
  --root 500 \
  --outputpath ./results
```

#### Multiple Simulations
```bash
# Generate 1000 replicates
simo run \
  --tree "(A:0.1,B:0.1,(C:0.05,D:0.05):0.05);" \
  --root 1000 \
  --numsims 1000 \
  --outputpath ./large_simulation \
  --seed 42
```

### Parameter Variation

#### High Indel Rates
```bash
# Increase insertion and deletion rates
simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 500 \
  --insertion-rate 0.5 \
  --deletion-rate 0.3 \
  --zipfalpha 2.0 \
  --outputpath ./high_indel_study
```

#### Custom Zipf Parameters
```bash
# Adjust indel length distribution
simo run \
  --tree "(A:0.2,B:0.2);" \
  --root 1000 \
  --zipfalpha 1.5 \
  --truncate 20 \
  --outputpath ./short_indels
```

### Large-Scale Studies

#### Memory-Efficient Mode
```bash
# 10,000 simulations with file output
simo run \
  --tree "((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);" \
  --root 5000 \
  --numsims 10000 \
  --outputpath ./phylogenetic_study \
  --seed 42 \
  --loglevel INFO
```

#### Performance Benchmarking
```bash
# No file output for speed testing
simo run \
  --tree "(A:0.05,B:0.05);" \
  --root 1000 \
  --numsims 1000 \
  --loglevel WARNING
```

### Amino Acid Substitutions

#### Basic Substitution Model
```bash
# Enable JTT substitutions
simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 500 \
  --sequence-type protein \
  --enable-substitutions \
  --substitution-rate 1.0 \
  --outputpath ./protein_evolution
```

#### Algorithm Comparison
```bash
# Matrix-based substitutions
simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 500 \
  --sequence-type protein \
  --enable-substitutions \
  --substitution-algorithm matrix \
  --outputpath ./matrix_subs

# Gillespie-based substitutions
simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 500 \
  --sequence-type protein \
  --enable-substitutions \
  --substitution-algorithm gillespie \
  --outputpath ./gillespie_subs
```

#### Rate Variation Models
```bash
# Enable gamma-distributed rate variation
simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 500 \
  --sequence-type protein \
  --enable-substitutions \
  --enable-substitution-rate-variation \
  --gamma-alpha 0.5 \
  --gamma-categories 4 \
  --outputpath ./rate_variation

# Higher rate variation (lower alpha = more variation)
simo run \
  --tree "(A:0.2,B:0.2);" \
  --root 1000 \
  --sequence-type protein \
  --enable-substitutions \
  --enable-substitution-rate-variation \
  --gamma-alpha 0.2 \
  --gamma-categories 8 \
  --outputpath ./high_rate_variation
```

### Output Mode Control

#### Split Mode (Default)
```bash
# Each simulation in separate file (msa_1.fasta, msa_2.fasta, ...)
simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 500 \
  --numsims 10 \
  --output-mode split \
  --outputpath ./split_output
```

#### Aggregate Mode
```bash
# All simulations in single file
simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 500 \
  --numsims 100 \
  --output-mode aggregate \
  --outputpath ./aggregate_output
```

#### Memory-Only Mode
```bash
# No file output, keep results in memory for programmatic use
simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 500 \
  --numsims 50 \
  --output-mode none
```

### Root Sequence and Alignment Options

#### Save Root Sequence
```bash
# Include ancestral sequence in output files
simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 500 \
  --sequence-type protein \
  --enable-substitutions \
  --save-root \
  --outputpath ./with_root
```

#### Unaligned Output
```bash
# Remove gaps for downstream analysis
simo run \
  --tree "(A:0.2,B:0.2);" \
  --root 1000 \
  --unalign \
  --outputpath ./unaligned_seqs
```

### Development and Testing

#### Debug Mode
```bash
# Verbose logging for debugging
simo run \
  --tree "(A:0.01,B:0.01);" \
  --root 50 \
  --numsims 3 \
  --loglevel DEBUG \
  --outputpath ./test_output
```

#### Performance Profiling
```bash
# Profile with cProfile
uv run python -m cProfile -o profile.out -m simo.cli run \
  --tree "((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);" \
  --root 10000 \
  --numsims 100
```

### Complex Phylogenetic Studies

#### Multi-taxon Analysis
```bash
# Large tree with varied branch lengths
simo run \
  --tree "((A:0.2,B:0.2):0.1,((C:0.1,D:0.1):0.1,E:0.2):0.1);" \
  --root 2000 \
  --numsims 50 \
  --insertion-rate 0.3 \
  --deletion-rate 0.2 \
  --zipfalpha 2.0 \
  --seed 12345 \
  --outputpath ./multi_taxon_study
```

#### Comparative Evolution
```bash
# Compare different evolutionary scenarios
for rate in 0.1 0.3 0.5; do
  simo run \
    --tree "(A:0.1,B:0.1);" \
    --root 1000 \
    --insertion-rate $rate \
    --deletion-rate $rate \
    --numsims 100 \
    --outputpath ./rate_${rate}_study \
    --seed 42
done
```

## Output Structure

When using `--outputpath`, SIMO creates different directory structures based on `--output-mode`:

### Split Mode (Default)
Each simulation produces a separate FASTA file:

```
output_directory/
├── simulation_YYYY-MM-DD_HH-MM-SS/
│   ├── msa_1.fasta          # Multiple sequence alignment
│   ├── msa_2.fasta          # (one per simulation)
│   ├── msa_3.fasta
│   ├── ...
│   └── simulation_log.txt   # Simulation parameters and statistics
```

### Aggregate Mode
All simulations are combined into a single FASTA file:

```
output_directory/
├── simulation_YYYY-MM-DD_HH-MM-SS/
│   ├── <tree_name>_all_msas.fasta    # All MSAs concatenated
│   └── simulation_log.txt            # Simulation parameters and statistics
```

### None Mode
No files are written to disk. Results are kept in memory only for programmatic access.

## FASTA Output Formats

### Indel-Only Simulations (Default)
Sequences use 'X' for position identifiers and '-' for gaps:

```fasta
>A
XXXXXXXXXX--XXXXXXXX
>B
XXXX--XXXXXXXXXXXXXX
>C
XXX---XXXXXXXXXXXXXX
>D
XXXXXXXXXXXXXXXXX-XX
```

### DNA Sequences
```fasta
>A
ATCGATCG--ATCGATCG
>B
ATCG--CGATCGATCGA
>C
ATC---CGATCGATCGA
>D
ATCGATCGATC---TCGA
```

### Protein Sequences
```fasta
>A
MKTLRNESAQIK--GDVW
>B
MKT---NESAQIKLLGDVW
>C
MKTLR-NESAQIK--GDVW
>D
MKTLRNNE--QIKLLGDVW
```

## Performance Monitoring

### Log Analysis
```bash
# Monitor simulation progress
tail -f logs/simo_*.log | grep "took"

# Check memory usage patterns
tail -f logs/simo_*.log | grep "memory"
```

### Timing Large Runs
```bash
# Time execution
time simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 1000 \
  --numsims 1000 \
  --loglevel WARNING
```

## Common Issues and Solutions

### Memory Limitations
If you encounter memory issues with large simulations:

```bash
# Use file output mode to reduce memory usage
simo run \
  --tree "large_tree.nwk" \
  --root 10000 \
  --numsims 1000 \
  --outputpath ./results  # This enables memory-efficient mode

# Break large runs into smaller batches
for i in {1..10}; do
  simo run \
    --tree "large_tree.nwk" \
    --root 10000 \
    --numsims 100 \
    --outputpath ./batch_$i \
    --seed $((42 + i))
done
```

### Performance Optimization
```bash
# Reduce logging for faster execution
simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 1000 \
  --numsims 1000 \
  --loglevel ERROR  # Minimal logging

# Use appropriate root length for your study
# Longer sequences = more computation time
```

### Reproducibility
```bash
# Always set seed for reproducible results
simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 500 \
  --numsims 100 \
  --seed 42  # Same seed = same results
```