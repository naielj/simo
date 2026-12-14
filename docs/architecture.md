# Architecture

SIMO follows a modular architecture with clear separation of concerns, designed for maintainability, extensibility, and performance.

## System Overview

```mermaid
graph TD
    A[CLI Interface] --> CB[CLI Callbacks]
    A --> OP[CLI Options]
    A --> O[Output Manager]
    A --> R[Simulation Runner]
    R --> B[Simulator]
    B --> C[SequenceEvolver]
    B --> S[SubstitutionEvolver]
    B --> D[Tree]
    B --> E[SimulationConfig]
    C --> F[EvolvingSequence]
    C --> G[SuperSequence]
    S --> M[Substitution Models]
    M --> J[JTT Model]
    D --> H[Node]
    B --> I[MSA]

    F --> L[List-based Storage]
    G --> K[Position Mapping]
    C --> P[Gillespie Algorithm]
    C --> Z[Zipf Sampling]
```

## Core Design Principles

### Separation of Concerns
Each module has a single, well-defined responsibility:
- **CLI layer**: User interface and argument validation
- **Simulation layer**: Core evolutionary algorithms
- **Data layer**: Sequence storage and manipulation
- **I/O layer**: File handling and output formatting

### Pluggable Architecture
Key components are designed for extensibility:
- **Substitution models** via protocol-based registry system
- **Output formats** through configurable I/O managers
- **Sequence types** with alphabet abstraction

### Performance-First Design
- **Memory efficiency**: Smart memory management and dtype selection
- **Algorithmic optimization**: O(1) lookups and optimized data structures
- **Lazy evaluation**: Deferred computation where beneficial

## Module Architecture

### CLI Layer

#### CLI Interface (`cli.py`)
Entry point using Click's decorator-based command structure:

```python
@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx: click.Context) -> None:
    """SIMO - Phylogenetic Sequence Evolution Simulator."""
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


@cli.command()
@click.option("--preset", type=str, is_eager=True, callback=preset_callback)
@core_options
@indel_options
@substitution_options
@rate_variation_options
@output_options
@logging_options
def run(**kwargs) -> None:
    """Run sequence evolution simulation."""
    warnings = validate_all(kwargs)
    for warning in warnings:
        logger.warning(warning)

    config = build_config(kwargs)
    run_cli_simulation(config, kwargs)
```

The CLI provides three subcommands:
- `run` - Full simulation with all options
- `demo` - Quick demonstration with preset parameters
- `presets` - List available preset configurations

#### CLI Callbacks (`cli_callbacks.py`)
Modular validation functions for cross-option checking:

```python
def validate_substitution_config(params: dict[str, Any]) -> None:
    """Validate substitution model and sequence type compatibility."""
    if enable_subs and model in PROTEIN_MODELS and seq_type != "protein":
        raise click.UsageError(f"Model '{model}' requires --sequence-type protein")


def validate_rate_variation_config(params: dict[str, Any]) -> None:
    """Ensure rate variation requires substitutions to be enabled."""
    if enable_rate_var and not enable_subs:
        raise click.UsageError("Rate variation requires --enable-substitutions")


def validate_output_config(params: dict[str, Any]) -> list[str]:
    """Check output configuration and return warnings for non-fatal issues."""
    # Returns warnings like "Output path provided but mode is 'none'"


def validate_all(params: dict[str, Any]) -> list[str]:
    """Run all validations; raises on errors, returns warnings."""
    validate_substitution_config(params)
    validate_rate_variation_config(params)
    return validate_output_config(params)
```

#### CLI Options (`cli_options.py`)
Reusable Click option decorators organized by concern:

```python
def core_options(f):
    """Core simulation parameters: --root, --tree, --numsims, --seed"""
    ...

def indel_options(f):
    """Indel parameters: --insertion-rate, --deletion-rate, --zipfalpha, --truncate"""
    ...

def substitution_options(f):
    """Substitution parameters: --sequence-type, --enable-substitutions,
    --substitution-algorithm, --substitution-rate, --substitution-model"""
    ...

def rate_variation_options(f):
    """Rate variation: --enable-substitution-rate-variation, --gamma-alpha, --gamma-categories"""
    ...

def output_options(f):
    """Output handling: --outputpath, --output-mode, --output-filename, --save-root, --unalign"""
    ...

def logging_options(f):
    """Logging configuration: --loglevel"""
    ...
```

These decorators are stacked on commands to compose the full option set while keeping each concern modular and testable.

#### Output Manager (`output_manager.py`)
Handles file I/O and output formatting:

```python
class OutputManager:
    """Manages output file generation and formatting"""
    
    def create_output_directory(self, base_path: str) -> str:
        """Create timestamped output directory"""
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_dir = Path(base_path) / f"simulation_{timestamp}"
        output_dir.mkdir(parents=True, exist_ok=True)
        return str(output_dir)
    
    def write_msa_files(self, msas: List[MSA], output_dir: str) -> None:
        """Write MSAs to individual FASTA files"""
        for i, msa in enumerate(msas):
            filename = Path(output_dir) / f"msa_{i}.fasta"
            self.write_fasta(msa, filename)
```

#### Simulation Runner (`simulation_runner.py`)
Orchestrates simulation execution:

```python
class SimulationRunner:
    """Orchestrates simulation execution with different output modes"""
    
    def run_with_file_output(self, output_path: str, n_sims: int) -> None:
        """Memory-efficient mode: write files during simulation"""
        output_dir = self.output_manager.create_output_directory(output_path)
        
        for i in range(n_sims):
            msa = self.simulator.simulate_single()
            filename = Path(output_dir) / f"msa_{i}.fasta"
            self.output_manager.write_fasta(msa, filename)
    
    def run_in_memory(self, n_sims: int) -> List[MSA]:
        """Programmatic mode: collect results in memory"""
        results = []
        for _ in range(n_sims):
            msa = self.simulator.simulate_single()
            results.append(msa)
        return results
```

### Simulation Layer

#### Simulator (`simulator.py`)
Main simulation orchestrator responsible for one simulation at a time:

- Initializes per-simulation state (tree copy, super sequence, evolvers, RNG)
- Delegates phase 1 (indels) to `phases.indel_phase.IndelPhase`
- Delegates phase 2 (substitutions) to `phases.substitution_phase.SubstitutionPhase` when enabled
- Uses `SequenceMerger` to combine indel placeholders with substitution output
- Returns an `MSA` object to callers such as `SimulationRunner` or the CLI

#### Configuration Management (`config.py`)
Central configuration with validation:

```python
@dataclass
class SimulationConfig:
    """Central configuration management with validation"""
    tree: str
    root_length: int
    insertion_rate: float = 0.1
    deletion_rate: float = 0.1
    zipf_alpha: float = 2.0
    truncation: int = 50
    random_seed: Optional[int] = None
    sequence_type: str = "string"
    enable_substitutions: bool = False
    substitution_rate: float = 1.0
    substitution_model: str = "jtt"
    substitution_algorithm: str = "matrix"
    dtype: np.dtype = field(init=False)  # Auto-selected
    
    def __post_init__(self):
        """Post-initialization validation and dtype selection"""
        self._validate_config()
        self.dtype = self._select_dtype()
    
    def _select_dtype(self) -> np.dtype:
        """Automatically select appropriate dtype based on sequence length"""
        if self.root_length < 256:
            return np.uint8
        elif self.root_length < 65536:
            return np.uint16
        else:
            return np.uint32
```

### Data Layer

#### Sequence Classes (`sequence.py`)
Optimized sequence implementations for different use patterns:

```python
class EvolvingSequence:
    """Sequence optimized for branch evolution with frequent modifications"""
    
    def __init__(self, data: List[int]):
        self.data = data.copy()
    
    def insert(self, position: int, values: List[int]) -> None:
        """Insert values at specified position"""
        self.data[position:position] = values
    
    def delete(self, start: int, end: int) -> None:
        """Delete range of positions (inclusive)"""
        del self.data[start:end+1]
    
    def copy(self) -> 'EvolvingSequence':
        """Create deep copy for branch inheritance"""
        return EvolvingSequence(self.data)


class SuperSequence:
    """Global position tracking with O(1) lookup and append-only growth"""
    
    def __init__(self, data: List[int]):
        self.data = data.copy()
        self.position_map: Dict[int, int] = {}
        
        # Build position map and validate no duplicates
        for idx, val in enumerate(self.data):
            if val in self.position_map:
                raise ValueError(f"Duplicate value {val} at initialization")
            self.position_map[val] = idx
    
    def append(self, values: List[int]) -> None:
        """Append new positions (used for insertions)"""
        start_idx = len(self.data)
        for i, val in enumerate(values):
            if val in self.position_map:
                raise ValueError(f"Duplicate value {val}")
            self.data.append(val)
            self.position_map[val] = start_idx + i
    
    def get_index(self, value: int) -> int:
        """O(1) lookup of value's position in super sequence"""
        return self.position_map[value]
```

#### Tree Structure (`tree.py`)
Phylogenetic tree representation with Newick parsing:

```python
class Node:
    """Tree node with sequence attachment and parent/child relationships"""
    
    def __init__(self, name: str, sequence: Optional[EvolvingSequence] = None):
        self.name = name
        self.sequence = sequence
        self.children: List[Node] = []
        self.parent: Optional[Node] = None
        self.distance_to_parent: float = 0.0
    
    def is_leaf(self) -> bool:
        """Check if this is a leaf node"""
        return len(self.children) == 0
    
    def get_leaves(self) -> List['Node']:
        """Get all leaf nodes in subtree"""
        if self.is_leaf():
            return [self]
        
        leaves = []
        for child in self.children:
            leaves.extend(child.get_leaves())
        return leaves


class Tree:
    """Phylogenetic tree with Newick parsing and traversal methods"""
    
    def __init__(self, root: Node):
        self.root = root
    
    @classmethod
    def from_newick(cls, newick: str) -> 'Tree':
        """Parse Newick format string into tree structure"""
        # Newick parsing implementation
        root = parse_newick_string(newick)
        return cls(root)
    
    def get_all_nodes(self) -> List[Node]:
        """Get all nodes via breadth-first traversal"""
        nodes = []
        queue = [self.root]
        
        while queue:
            node = queue.pop(0)
            nodes.append(node)
            queue.extend(node.children)
        
        return nodes
```

### Evolution Layer

#### Sequence Evolution (`evolve.py`)
Core indel evolution using Gillespie algorithm:

```python
class SequenceEvolver:
    """Core evolution engine implementing Gillespie algorithm for indels"""
    
    def __init__(self, config: SimulationConfig, rng: np.random.Generator):
        self.config = config
        self.rng = rng
    
    def evolve_branch(self, sequence: EvolvingSequence, branch_length: float, 
                     super_sequence: SuperSequence, max_position: int) -> Tuple[EvolvingSequence, int]:
        """Evolve sequence along branch using Gillespie algorithm"""
        new_sequence = sequence.copy()
        current_time = 0.0
        current_max_position = max_position
        
        total_rate = self.config.insertion_rate + self.config.deletion_rate
        if total_rate == 0:
            return new_sequence, current_max_position
        
        while current_time < branch_length:
            # Sample time to next event
            tau = self.rng.exponential(1.0 / total_rate)
            
            if current_time + tau >= branch_length:
                break
            
            # Select event type
            if self.rng.random() < self.config.insertion_rate / total_rate:
                current_max_position = self._handle_insertion(
                    new_sequence, super_sequence, current_max_position
                )
            else:
                self._handle_deletion(new_sequence)
            
            current_time += tau
        
        return new_sequence, current_max_position
    
    def _handle_insertion(self, sequence: EvolvingSequence, super_sequence: SuperSequence,
                         max_position: int) -> int:
        """Handle insertion event"""
        if len(sequence.data) == 0:
            return max_position
        
        # Sample insertion position and length
        pos = self.rng.integers(0, len(sequence.data) + 1)
        length = self._sample_indel_length()
        
        # Create new position identifiers
        new_positions = list(range(max_position + 1, max_position + 1 + length))
        
        # Insert into both sequences
        sequence.insert(pos, new_positions)
        super_sequence.append(new_positions)
        
        return max_position + length
    
    def _sample_indel_length(self) -> int:
        """Sample indel length from Zipf distribution using rejection sampling"""
        while True:
            u = self.rng.random()
            k = int(u ** (-1 / (self.config.zipf_alpha - 1)))
            if k <= self.config.truncation and k >= 1:
                return k
```

#### Substitution Evolution (`substitution.py`)
Amino acid substitution evolution:

```python
class SubstitutionEvolver:
    """Handles amino acid substitution evolution along phylogenetic trees"""
    
    def __init__(self, config: SimulationConfig, rng: np.random.Generator):
        self.config = config
        self.rng = rng
        
        # Load substitution model
        from .models.registry import load_model
        self.model = load_model(config.substitution_model)
        
        # Select algorithm
        if config.substitution_algorithm == "gillespie":
            self.algorithm = GillespieSubstitution(self.model, rng)
        else:
            self.algorithm = MatrixSubstitution(self.model, rng)
    
    def evolve_subtree(self, root: Node, branch_length: float) -> None:
        """Evolve substitutions along branch"""
        if root.sequence is None:
            return
        
        # Convert to amino acid indices
        aa_sequence = self._convert_to_amino_acids(root.sequence)
        
        # Apply substitutions
        evolved_sequence = self.algorithm.evolve_sequence(aa_sequence, branch_length)
        
        # Update node sequence
        root.sequence = self._convert_from_amino_acids(evolved_sequence, root.sequence)
```

### Substitution Models

#### Model Architecture (`models/base.py`)
Protocol-based substitution model interface:

```python
class SubstitutionModel(Protocol):
    """Protocol defining the interface for substitution models"""
    
    alphabet_size: int
    
    @property
    def name(self) -> str:
        """Return model name"""
        ...
    
    def transition_probability(self, t: float) -> np.ndarray:
        """Return P(t) matrix for evolutionary time t"""
        ...
```

#### Model Registry (`models/registry.py`)
Runtime model registration and loading:

```python
# Global registry
_REGISTRY: Dict[str, Type[SubstitutionModel]] = {}

def register_model(name: str):
    """Decorator to register substitution model"""
    def _wrap(cls: Type[SubstitutionModel]) -> Type[SubstitutionModel]:
        if name.lower() in _REGISTRY:
            raise ValueError(f"Model '{name}' already registered")
        _REGISTRY[name.lower()] = cls
        return cls
    return _wrap

def load_model(name: str, **kwargs) -> SubstitutionModel:
    """Load and instantiate model by name"""
    if name.lower() not in _REGISTRY:
        available = list(_REGISTRY.keys())
        raise ValueError(f"Unknown model: '{name}'. Available: {available}")
    
    model_class = _REGISTRY[name.lower()]
    return model_class(**kwargs)
```

#### JTT Model Implementation (`models/jtt.py`)
JTT substitution model:

```python
@register_model("jtt")
class JTTModel:
    """Jones-Taylor-Thornton amino acid substitution model"""
    
    alphabet_size = 20
    
    def __init__(self):
        self._load_rate_matrix()
        self._compute_eigensystem()
    
    @property
    def name(self) -> str:
        return "jtt"
    
    def transition_probability(self, t: float) -> np.ndarray:
        """Compute P(t) = exp(Qt) using eigendecomposition"""
        if t < 0:
            raise ValueError("Time must be non-negative")
        
        # P(t) = U * diag(exp(lambda_i * t)) * U^-1
        exp_lambda_t = np.exp(self.eigenvalues * t)
        return self.eigenvectors @ np.diag(exp_lambda_t) @ self.eigenvectors_inv
```

### MSA Generation Layer

#### MSA Construction (`msa.py`)
Multiple sequence alignment generation:

```python
class MSA:
    """Multiple sequence alignment representation"""
    
    def __init__(self, sequences: Dict[str, List[int]], super_sequence: SuperSequence):
        self.sequences = sequences
        self.super_sequence = super_sequence
        self.alignment = self._build_alignment()
    
    def _build_alignment(self) -> Dict[str, List[str]]:
        """Build alignment by mapping sequences against super_sequence"""
        alignment = {}
        
        for name, sequence in self.sequences.items():
            aligned_seq = []
            seq_idx = 0
            
            for super_val in self.super_sequence.data:
                if (seq_idx < len(sequence) and 
                    sequence[seq_idx] == super_val):
                    aligned_seq.append(str(super_val))
                    seq_idx += 1
                else:
                    aligned_seq.append("-")
            
            alignment[name] = aligned_seq
        
        return self._remove_gap_columns(alignment)
    
    def _remove_gap_columns(self, alignment: Dict[str, List[str]]) -> Dict[str, List[str]]:
        """Remove columns that are gaps in all sequences"""
        if not alignment:
            return alignment
        
        seq_names = list(alignment.keys())
        seq_length = len(alignment[seq_names[0]])
        
        # Find columns to keep
        columns_to_keep = []
        for col in range(seq_length):
            if any(alignment[name][col] != "-" for name in seq_names):
                columns_to_keep.append(col)
        
        # Build filtered alignment
        filtered = {}
        for name in seq_names:
            filtered[name] = [alignment[name][col] for col in columns_to_keep]
        
        return filtered
```

### Validation Layer

Standalone harnesses in `validation/` verify SIMO's internal correctness. Cross-simulator comparison against other simulators is done outside this repository.

- `validation/substitution_row_test.py` -- per-row distribution tests against `P(t)` (Section 4)
- `validation/indel_validation.py` -- internal indel invariant checks (Section 5)
- `validation/three_phase_validation.py` -- end-to-end three-phase invariants and cross-algorithm consistency (Section 6)

## Data Flow

The simulation follows a well-defined pipeline:

### 1. Configuration Phase
```
CLI Args → Validator → SimulationConfig → Simulator
```

### 2. Initialization Phase
```
Newick String → Tree → Root Sequence + SuperSequence
```

### 3. Evolution Phase
```
For each branch:
  Parent Sequence → Gillespie Algorithm → Child Sequence
  Update SuperSequence with new positions
```

### 4. Substitution Phase (Optional)
```
For each node:
  Integer Sequence → Amino Acid Sequence → Substitution Model → Evolved AA Sequence
```

### 5. MSA Generation Phase
```
Leaf Sequences + SuperSequence → Alignment → Gap Removal → FASTA Output
```

## Performance Design Patterns

### Memory Efficiency
- **Lazy evaluation**: MSA generation deferred until needed
- **Copy-on-write**: Sequences copied only when modified
- **Dynamic typing**: Automatic dtype selection based on sequence size
- **Streaming I/O**: File output without memory accumulation

### Computational Efficiency
- **O(1) position lookups**: SuperSequence position_map
- **Optimized insertions**: List slicing for sequence modifications
- **Vectorized operations**: NumPy arrays where possible
- **Algorithm selection**: Matrix vs. Gillespie based on performance needs

### Scalability Patterns
- **Modular evolution**: Independent branch processing
- **Configurable precision**: Different dtypes for different scales
- **Memory modes**: File vs. memory output based on use case
- **Batch processing**: Multiple simulations with constant memory footprint

This architecture enables SIMO to efficiently handle diverse evolutionary simulation scenarios while maintaining code clarity and extensibility.
