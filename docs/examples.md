# Examples

This guide provides comprehensive examples for using SIMO across various research scenarios, from basic simulations to complex phylogenetic studies.

## Table of Contents

- [Basic Usage](#basic-usage)
- [Research Workflows](#research-workflows)
- [Parameter Studies](#parameter-studies)
- [Amino Acid Substitutions](#amino-acid-substitutions)
- [Large-Scale Simulations](#large-scale-simulations)
- [Python API Usage](#python-api-usage)
- [Output Analysis](#output-analysis)

## Basic Usage

### Quick Demo

The fastest way to see SIMO in action:

```bash
# Run the built-in demo
simo demo

# Quiet mode - just the FASTA output
simo demo -q

# Save demo output to file
simo demo -o demo_alignment.fasta
```

The demo simulates protein evolution on a mammalian tree (Human, Chimp, Mouse, Rat) with the JTT substitution model.

### Your First Simulation

Start with the simplest possible simulation:

```bash
# Generate a single MSA from two sequences
simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 100 \
  --outputpath ./first_simulation
```

**Output**: Creates `./first_simulation/msa_0.fasta` with evolved sequences.

### Understanding the Parameters

```bash
# Explained step-by-step
simo run \
  --tree "(A:0.1,B:0.1);"        # Two species, 0.1 time units from root
  --root 500                      # Start with 500 positions
  --insertion-rate 0.2            # Higher insertion rate
  --deletion-rate 0.1             # Lower deletion rate  
  --zipfalpha 2.0                 # Moderate indel lengths
  --numsims 10                    # Generate 10 MSAs
  --seed 42                       # For reproducibility
  --outputpath ./parameter_demo
```

### Examining Different Tree Topologies

```bash
# Two-taxon tree
simo run \
  --tree "(A:0.5,B:0.5);" \
  --root 300 --outputpath ./two_taxon

# Four-taxon symmetric tree
simo run \
  --tree "((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);" \
  --root 300 --outputpath ./four_taxon_symmetric

# Four-taxon asymmetric tree
simo run \
  --tree "(A:0.3,(B:0.1,(C:0.05,D:0.05):0.05):0.2);" \
  --root 300 --outputpath ./four_taxon_asymmetric
```

## Research Workflows

### Phylogenetic Method Testing

Generate test datasets with known evolutionary history for evaluating phylogenetic reconstruction methods:

```bash
# Create dataset with known tree topology
TREE="((A:0.05,B:0.05):0.05,((C:0.03,D:0.03):0.02,E:0.05):0.05);"

# Generate training data
simo run \
  --tree "$TREE" \
  --root 2000 \
  --insertion-rate 0.15 \
  --deletion-rate 0.10 \
  --numsims 100 \
  --seed 12345 \
  --outputpath ./phylo_method_training

# Generate test data with different parameters
simo run \
  --tree "$TREE" \
  --root 2000 \
  --insertion-rate 0.25 \
  --deletion-rate 0.15 \
  --numsims 50 \
  --seed 54321 \
  --outputpath ./phylo_method_testing
```

### Alignment Algorithm Evaluation

Test MSA software with controlled indel patterns:

```bash
# Low indel complexity
simo run \
  --tree "((A:0.02,B:0.02):0.02,(C:0.02,D:0.02):0.02);" \
  --root 1000 \
  --insertion-rate 0.05 \
  --deletion-rate 0.05 \
  --zipfalpha 3.0 \
  --truncate 10 \
  --numsims 25 \
  --outputpath ./alignment_eval_easy

# High indel complexity  
simo run \
  --tree "((A:0.15,B:0.15):0.15,(C:0.15,D:0.15):0.15);" \
  --root 1000 \
  --insertion-rate 0.4 \
  --deletion-rate 0.3 \
  --zipfalpha 1.5 \
  --truncate 50 \
  --numsims 25 \
  --outputpath ./alignment_eval_hard
```

### Comparative Genomics Studies

Simulate gene family evolution:

```bash
# Ancient gene duplication scenario
simo run \
  --tree "(((Gene1A:0.1,Gene1B:0.1):0.8,Gene1C:0.9):0.1,((Gene2A:0.05,Gene2B:0.05):0.85,Gene2C:0.9):0.1);" \
  --root 1500 \
  --insertion-rate 0.1 \
  --deletion-rate 0.12 \
  --numsims 20 \
  --outputpath ./gene_family_ancient

# Recent gene duplication scenario  
simo run \
  --tree "(((Gene1A:0.01,Gene1B:0.01):0.19,Gene1C:0.2):0.8,Gene2:1.0);" \
  --root 1500 \
  --insertion-rate 0.08 \
  --deletion-rate 0.10 \
  --numsims 20 \
  --outputpath ./gene_family_recent
```

## Parameter Studies

### Indel Rate Effects

Study how insertion/deletion rates affect sequence evolution:

```bash
# Create directory for parameter sweep
mkdir -p ./indel_rate_study

# Low indel rates
for rate in 0.02 0.05 0.1; do
  simo run \
    --tree "(A:0.1,B:0.1);" \
    --root 1000 \
    --insertion-rate $rate \
    --deletion-rate $rate \
    --numsims 50 \
    --seed 42 \
    --outputpath ./indel_rate_study/rate_${rate}
done

# High indel rates
for rate in 0.2 0.4 0.6; do
  simo run \
    --tree "(A:0.1,B:0.1);" \
    --root 1000 \
    --insertion-rate $rate \
    --deletion-rate $rate \
    --numsims 50 \
    --seed 42 \
    --outputpath ./indel_rate_study/rate_${rate}
done
```

### Zipf Parameter Effects

Examine how indel length distributions affect evolution:

```bash
# Create directory for Zipf parameter study
mkdir -p ./zipf_study

# Heavy-tailed distribution (many long indels)
simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 1000 \
  --zipfalpha 1.5 \
  --truncate 100 \
  --insertion-rate 0.2 \
  --deletion-rate 0.2 \
  --numsims 30 \
  --outputpath ./zipf_study/heavy_tail

# Light-tailed distribution (mostly short indels)
simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 1000 \
  --zipfalpha 3.0 \
  --truncate 20 \
  --insertion-rate 0.2 \
  --deletion-rate 0.2 \
  --numsims 30 \
  --outputpath ./zipf_study/light_tail
```

### Branch Length Effects

Study evolutionary divergence patterns:

```bash
# Short branches (closely related)
simo run \
  --tree "(A:0.01,B:0.01);" \
  --root 2000 \
  --numsims 40 \
  --outputpath ./branch_study/short_branches

# Medium branches (moderately related)
simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 2000 \
  --numsims 40 \
  --outputpath ./branch_study/medium_branches

# Long branches (distantly related)
simo run \
  --tree "(A:0.5,B:0.5);" \
  --root 2000 \
  --numsims 40 \
  --outputpath ./branch_study/long_branches
```

## Amino Acid Substitutions

### Basic Protein Evolution

Enable amino acid substitutions with the JTT model:

```bash
# Standard protein evolution
simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 500 \
  --sequence-type protein \
  --enable-substitutions \
  --substitution-rate 1.0 \
  --numsims 20 \
  --outputpath ./protein_basic
```

### Using Different Substitution Models

SIMO supports JTT, WAG, and LG protein substitution models, plus JC for DNA:

```bash
# Use JTT model (default)
simo run \
  --tree "(A:0.2,B:0.2);" \
  --root 500 \
  --sequence-type protein \
  --enable-substitutions \
  --substitution-model jtt \
  --outputpath ./protein_jtt

# Use WAG model (often better for diverse proteins)
simo run \
  --tree "(A:0.2,B:0.2);" \
  --root 500 \
  --sequence-type protein \
  --enable-substitutions \
  --substitution-model wag \
  --outputpath ./protein_wag

# Use LG model (most recent, superior performance)
simo run \
  --tree "(A:0.2,B:0.2);" \
  --root 500 \
  --sequence-type protein \
  --enable-substitutions \
  --substitution-model lg \
  --outputpath ./protein_lg
```

### Comparing Substitution Algorithms

Test matrix vs. Gillespie algorithms:

```bash
# Matrix-based substitutions
simo run \
  --tree "((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);" \
  --root 600 \
  --sequence-type protein \
  --enable-substitutions \
  --substitution-algorithm matrix \
  --numsims 15 \
  --outputpath ./protein_matrix

# Gillespie-based substitutions  
simo run \
  --tree "((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);" \
  --root 600 \
  --sequence-type protein \
  --enable-substitutions \
  --substitution-algorithm gillespie \
  --numsims 15 \
  --outputpath ./protein_gillespie
```

### Protein Family Evolution

Simulate realistic protein family divergence:

```bash
# Conservative protein family (low substitution rate)
simo run \
  --tree "(((A:0.05,B:0.05):0.1,C:0.15):0.2,((D:0.08,E:0.08):0.17,F:0.25):0.1);" \
  --root 800 \
  --sequence-type protein \
  --enable-substitutions \
  --substitution-rate 0.5 \
  --insertion-rate 0.05 \
  --deletion-rate 0.04 \
  --numsims 25 \
  --outputpath ./protein_family_conservative

# Rapidly evolving protein family
simo run \
  --tree "(((A:0.2,B:0.2):0.3,C:0.5):0.4,((D:0.3,E:0.3):0.4,F:0.7):0.2);" \
  --root 800 \
  --sequence-type protein \
  --enable-substitutions \
  --substitution-rate 2.0 \
  --insertion-rate 0.15 \
  --deletion-rate 0.12 \
  --numsims 25 \
  --outputpath ./protein_family_rapid
```

## Large-Scale Simulations

### High-Throughput Studies

Generate thousands of MSAs efficiently:

```bash
# Large-scale phylogenetic simulation (memory efficient)
simo run \
  --tree "((A:0.1,B:0.1):0.1,((C:0.05,D:0.05):0.05,E:0.1):0.1);" \
  --root 3000 \
  --numsims 5000 \
  --insertion-rate 0.15 \
  --deletion-rate 0.12 \
  --seed 2024 \
  --loglevel WARNING \
  --outputpath ./large_scale_study

# Monitor progress
tail -f logs/simo_*.log | grep "Simulation"
```

### Batched Simulations

Break large studies into manageable batches:

```bash
#!/bin/bash
# batch_simulation.sh - Run simulations in batches

TREE="((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);"
BATCH_SIZE=500
TOTAL_SIMS=5000
BASE_SEED=42

for ((batch=1; batch<=10; batch++)); do
  echo "Running batch $batch..."
  SEED=$((BASE_SEED + batch))
  
  simo run \
    --tree "$TREE" \
    --root 2000 \
    --numsims $BATCH_SIZE \
    --seed $SEED \
    --loglevel ERROR \
    --outputpath ./batched_study/batch_${batch} &
    
  # Run 3 batches in parallel
  if (( batch % 3 == 0 )); then
    wait  # Wait for current batch to finish
  fi
done

wait  # Wait for all remaining batches
echo "All batches completed!"
```

### Performance Benchmarking

Test SIMO's performance limits:

```bash
# Speed test - no file output
echo "Testing simulation speed..."
time simo run \
  --tree "(A:0.1,B:0.1);" \
  --root 5000 \
  --numsims 1000 \
  --loglevel ERROR

# Memory test - large sequences
echo "Testing memory efficiency..."
time simo run \
  --tree "((A:0.05,B:0.05):0.05,((C:0.03,D:0.03):0.02,E:0.05):0.05);" \
  --root 50000 \
  --numsims 10 \
  --outputpath ./memory_test \
  --loglevel ERROR

# Scalability test - many taxa
echo "Testing tree size scalability..."
LARGE_TREE="((((A:0.02,B:0.02):0.02,(C:0.02,D:0.02):0.02):0.02,((E:0.02,F:0.02):0.02,(G:0.02,H:0.02):0.02):0.02):0.02,((I:0.02,J:0.02):0.02,K:0.02):0.02);"

time simo run \
  --tree "$LARGE_TREE" \
  --root 1000 \
  --numsims 100 \
  --outputpath ./scalability_test \
  --loglevel ERROR
```

## Python API Usage

### Basic API Usage

```python
from simo.config import SimulationConfig
from simo.simulator import Simulator

# Configure simulation
config = SimulationConfig(
    tree="(A:0.1,B:0.1);",
    root_length=500,
    insertion_rate=0.2,
    deletion_rate=0.15,
    zipf_alpha=2.0,
    truncation=30,
    random_seed=42
)

# Run single simulation
simulator = Simulator(config)
msa = simulator.simulate_single()

# Access results
print(f"Number of sequences: {len(msa.sequences)}")
print(f"Alignment length: {len(msa.alignment['A'])}")
```

### Batch Processing with API

```python
import numpy as np
from pathlib import Path
from simo.config import SimulationConfig
from simo.simulator import Simulator
from simo.alignment_io import write_fasta

# Parameter sweep study
trees = [
    "(A:0.05,B:0.05);",
    "(A:0.1,B:0.1);", 
    "(A:0.2,B:0.2);"
]

indel_rates = [0.1, 0.2, 0.3]
output_dir = Path("./api_parameter_study")
output_dir.mkdir(exist_ok=True)

results = {}

for i, tree in enumerate(trees):
    for j, rate in enumerate(indel_rates):
        # Configure simulation
        config = SimulationConfig(
            tree=tree,
            root_length=1000,
            insertion_rate=rate,
            deletion_rate=rate,
            random_seed=42 + i*10 + j
        )
        
        # Run simulations
        simulator = Simulator(config)
        msas = []
        
        for sim in range(20):
            msa = simulator.simulate_single()
            msas.append(msa)
            
            # Save MSA
            filename = output_dir / f"tree{i}_rate{j}_sim{sim}.fasta"
            write_fasta(msa, filename)
        
        # Store results for analysis
        results[(i, j)] = msas
        print(f"Completed tree {i}, rate {rate}")

print(f"Generated {len(results)} parameter combinations")
```

### Advanced API Usage

```python
from simo.config import SimulationConfig
from simo.simulator import Simulator
from simo.tree import Tree
import numpy as np

# Custom analysis of simulation results
def analyze_msa(msa):
    """Calculate MSA statistics"""
    seq_names = list(msa.sequences.keys())
    alignment = msa.alignment
    
    # Calculate alignment statistics
    total_length = len(alignment[seq_names[0]])
    gap_counts = {name: alignment[name].count('-') for name in seq_names}
    
    # Calculate pairwise divergence
    divergences = {}
    for i, name1 in enumerate(seq_names):
        for j, name2 in enumerate(seq_names[i+1:], i+1):
            seq1 = alignment[name1]
            seq2 = alignment[name2]
            
            differences = sum(1 for a, b in zip(seq1, seq2) if a != b and a != '-' and b != '-')
            aligned_length = sum(1 for a, b in zip(seq1, seq2) if a != '-' or b != '-')
            
            divergences[(name1, name2)] = differences / aligned_length if aligned_length > 0 else 0
    
    return {
        'total_length': total_length,
        'gap_counts': gap_counts,
        'divergences': divergences
    }

# Run analysis
config = SimulationConfig(
    tree="((A:0.05,B:0.05):0.05,(C:0.1,D:0.1):0.05);",
    root_length=2000,
    insertion_rate=0.15,
    deletion_rate=0.12,
    random_seed=2024
)

simulator = Simulator(config)
statistics = []

for i in range(100):
    msa = simulator.simulate_single()
    stats = analyze_msa(msa)
    statistics.append(stats)
    
    if (i + 1) % 20 == 0:
        print(f"Completed {i + 1} simulations")

# Analyze results
avg_length = np.mean([s['total_length'] for s in statistics])
avg_gaps = np.mean([sum(s['gap_counts'].values()) for s in statistics])

print(f"Average alignment length: {avg_length:.1f}")
print(f"Average gaps per MSA: {avg_gaps:.1f}")
```

## Output Analysis

### Analyzing FASTA Files

```bash
# Count sequences in each MSA
find ./study_output -name "*.fasta" | head -5 | while read file; do
  echo "File: $(basename $file)"
  echo "Sequences: $(grep -c "^>" $file)"
  echo "Length: $(tail -n1 $file | wc -c)"
  echo "---"
done

# Calculate alignment statistics
python3 << 'EOF'
import glob
from collections import Counter

def analyze_fasta(filename):
    sequences = {}
    current_seq = None
    
    with open(filename) as f:
        for line in f:
            if line.startswith('>'):
                current_seq = line.strip()[1:]
                sequences[current_seq] = ""
            else:
                sequences[current_seq] += line.strip()
    
    if not sequences:
        return None
    
    # Calculate statistics
    seq_names = list(sequences.keys())
    alignment_length = len(sequences[seq_names[0]])
    
    # Count gaps and positions
    total_gaps = sum(seq.count('-') for seq in sequences.values())
    total_positions = len(sequences) * alignment_length
    gap_percentage = (total_gaps / total_positions) * 100
    
    return {
        'num_sequences': len(sequences),
        'alignment_length': alignment_length,
        'gap_percentage': gap_percentage
    }

# Analyze all FASTA files
files = glob.glob("./study_output/simulation_*/msa_*.fasta")
stats = []

for filename in files[:10]:  # Analyze first 10 files
    stat = analyze_fasta(filename)
    if stat:
        stats.append(stat)

if stats:
    avg_length = sum(s['alignment_length'] for s in stats) / len(stats)
    avg_gaps = sum(s['gap_percentage'] for s in stats) / len(stats)
    
    print(f"Analyzed {len(stats)} MSAs")
    print(f"Average alignment length: {avg_length:.1f}")
    print(f"Average gap percentage: {avg_gaps:.1f}%")
EOF
```

### Downstream Analysis Integration

```bash
# Example integration with common phylogenetic tools

# Convert to PHYLIP format (if needed)
python3 << 'EOF'
def fasta_to_phylip(fasta_file, phylip_file):
    sequences = {}
    current_seq = None
    
    with open(fasta_file) as f:
        for line in f:
            if line.startswith('>'):
                current_seq = line.strip()[1:]
                sequences[current_seq] = ""
            else:
                sequences[current_seq] += line.strip()
    
    with open(phylip_file, 'w') as f:
        f.write(f" {len(sequences)} {len(list(sequences.values())[0])}\n")
        for name, seq in sequences.items():
            f.write(f"{name[:10]:<10} {seq}\n")

# Convert first MSA to PHYLIP
fasta_to_phylip("./study_output/simulation_*/msa_0.fasta", "./msa_0.phy")
EOF

# Run basic phylogenetic analysis (if tools are available)
if command -v FastTree &> /dev/null; then
    echo "Running FastTree on generated MSA..."
    FastTree -nt < ./msa_0.phy > ./msa_0.tree
    echo "Tree written to msa_0.tree"
fi
```

These examples demonstrate SIMO's flexibility for various research applications. Start with basic examples and gradually incorporate more complex scenarios as needed for your specific research questions.