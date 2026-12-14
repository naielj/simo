"""Models package for substitution models with automatic registration.

Ensures all model classes are registered when package is imported.
"""
from .jtt import JTTModel, JTTConfig, JTTModelError
from .wag import WAGModel, WAGConfig, WAGModelError
from .lg import LGModel, LGConfig, LGModelError
from .jc import JCModel, JCConfig, JCModelError

__all__ = [
    'JTTModel', 'JTTConfig', 'JTTModelError',
    'WAGModel', 'WAGConfig', 'WAGModelError',
    'LGModel', 'LGConfig', 'LGModelError',
    'JCModel', 'JCConfig', 'JCModelError',
]

# Import triggers @register_model decorators, making models available via registry