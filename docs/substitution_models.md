# Substitution Models in SIMO

SIMO supports pluggable substitution models for amino acid evolution simulations. This document describes how to use existing models and create new ones.

## Using Substitution Models

### Available Models

- **jtt**: Jones-Taylor-Thornton model (default)
- **wag**: Whelan-Goldman model
- **lg**: Le-Gascuel model

### CLI Usage

```bash
# Use default JTT model
simo --enable-substitutions --sequence-type protein

# Explicitly specify JTT model
simo --enable-substitutions --sequence-type protein --substitution-model jtt

# Use WAG model
simo --enable-substitutions --sequence-type protein --substitution-model wag

# Use LG model
simo --enable-substitutions --sequence-type protein --substitution-model lg
```

### Runtime Model Discovery

List available models programmatically:

```python
from simo.models.registry import list_available_models
print("Available models:", list_available_models())
# Output: ['jtt', 'lg', 'wag']
```

### Model Details

#### JTT (Jones-Taylor-Thornton, 1992)
- First empirical protein substitution model
- Based on 16,000 observed amino acid changes from closely related proteins
- Well-suited for general protein evolution studies
- Default model in SIMO

**Reference:** Jones, D. T., Taylor, W. R., & Thornton, J. M. (1992). The rapid generation of mutation data matrices from protein sequences. *Computer Applications in the Biosciences*, 8(3), 275-282.

#### WAG (Whelan-Goldman, 2001)
- General empirical model derived from multiple protein families
- Estimated using maximum likelihood from 182 protein families (3,905 sequences)
- Often performs better than JTT on diverse protein datasets
- Widely used in modern phylogenetic analyses

**Reference:** Whelan, S., & Goldman, N. (2001). A general empirical model of protein evolution derived from multiple protein families using a maximum-likelihood approach. *Molecular Biology and Evolution*, 18(5), 691-699.

#### LG (Le-Gascuel, 2008)
- Most recent general empirical model for protein evolution
- Derived from 3,912 protein families from the Pfam database
- Superior performance on modern protein datasets compared to JTT and WAG
- Widely adopted as the default model in many phylogenetic software packages
- Improved statistical methodology using maximum likelihood with optimized convergence

**Reference:** Le, S. Q., & Gascuel, O. (2008). An improved general amino acid replacement matrix. *Molecular Biology and Evolution*, 25(7), 1307-1320.

## Creating New Substitution Models

### 1. Implement the Protocol Interface

Create a new model class implementing the `SubstitutionModel` protocol:

```python
# simo/models/lg.py
from __future__ import annotations
import numpy as np
from .base import SubstitutionModel
from .registry import register_model

@register_model("lg")
class LGModel:
    alphabet_size: int = 20

    def __init__(self) -> None:
        # Initialize your model data here
        self._Q = self._load_lg_rate_matrix()  # Your implementation

    @property
    def name(self) -> str:
        return "lg"

    def transition_probability(self, t: float) -> np.ndarray:
        """Return P(t) = exp(Q*t) transition probability matrix."""
        from scipy.linalg import expm
        return expm(self._Q * t)

    def _load_lg_rate_matrix(self) -> np.ndarray:
        # Your implementation to load LG rate matrix
        # Should return 20x20 rate matrix with row sums = 0
        pass
```

### 2. Register the Model

The `@register_model("name")` decorator automatically registers your model for runtime loading.

### 3. Add to Package Imports

Update `simo/models/__init__.py`:

```python
from .jtt import JTTModel, JTTConfig, JTTModelError
from .wag import WAGModel, WAGConfig, WAGModelError
from .lg import LGModel, LGConfig, LGModelError  # Add your new model

__all__ = [
    'JTTModel', 'JTTConfig', 'JTTModelError',
    'WAGModel', 'WAGConfig', 'WAGModelError',
    'LGModel', 'LGConfig', 'LGModelError',  # Add your new model
]
```

### 4. Protocol Requirements

Your model must implement:

- `alphabet_size: int` - Number of states (e.g., 20 for amino acids)
- `name` property returning lowercase model name
- `transition_probability(t: float) -> np.ndarray` method

The transition probability matrix must be:
- Shape: `(alphabet_size, alphabet_size)`
- Row-stochastic (each row sums to 1.0)
- Non-negative entries
- Identity matrix when `t=0`

### 5. Optional Features

For **Gillespie algorithm** support, add:

```python
@property
def rate_matrix(self) -> np.ndarray:
    """Return the rate matrix Q."""
    return self._Q.copy()
```

For **equilibrium frequency sampling**, add:

```python
@property  
def equilibrium_frequencies(self) -> np.ndarray:
    """Return stationary distribution."""
    return self._pi.copy()
```

## Testing New Models

Test your model with the existing test framework:

```python
from simo.models.registry import load_model

# Test basic functionality
model = load_model("lg")
P_t = model.transition_probability(0.1)

# Verify stochastic properties
assert P_t.shape == (20, 20)
assert np.allclose(P_t.sum(axis=1), 1.0)
assert np.all(P_t >= 0)
```

## Architecture Benefits

This pluggable architecture enables:

- **Easy extensibility**: Add new models by dropping a single file
- **Runtime selection**: `--substitution-model wag`
- **Clean separation**: Models are decoupled from simulation logic
- **Testing**: Mock models for unit tests
- **Performance**: Models can optimize internally (caching, etc.)

The design follows dependency injection principles, making the codebase maintainable and extensible while preserving backward compatibility.