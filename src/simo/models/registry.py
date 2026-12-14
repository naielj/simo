"""Model registry and factory system for substitution models.

Provides decorator-based registration and runtime loading of substitution models.
"""
from __future__ import annotations
from typing import Callable, Type, Dict, List
from .base import SubstitutionModel


# Global registry mapping lowercase model names to model classes
_REGISTRY: Dict[str, Type[SubstitutionModel]] = {}


def register_model(name: str) -> Callable[[Type[SubstitutionModel]], Type[SubstitutionModel]]:
    """Decorator to register a substitution model class by name.
    
    This decorator registers a model class in the global registry, making it
    available for runtime loading via load_model(). Model names are stored
    in lowercase for case-insensitive lookup.
    
    Args:
        name: The name to register this model under (case-insensitive)
        
    Returns:
        Decorator function that registers the class and returns it unchanged
        
    Examples:
        @register_model("jtt")
        class JTTModel:
            ...
            
        @register_model("WAG")  # Will be stored as "wag"
        class WAGModel:
            ...
    """
    lname = name.lower()
    
    def _wrap(cls: Type[SubstitutionModel]) -> Type[SubstitutionModel]:
        if lname in _REGISTRY:
            existing = _REGISTRY[lname]
            raise ValueError(
                f"Model name '{lname}' already registered to {existing.__name__}. "
                f"Cannot register {cls.__name__}"
            )
        
        _REGISTRY[lname] = cls
        return cls
    
    return _wrap


def load_model(name: str, **kwargs) -> SubstitutionModel:
    """Instantiate a registered substitution model by name.
    
    Args:
        name: Name of the model to load (case-insensitive)
        **kwargs: Additional keyword arguments passed to model constructor
        
    Returns:
        Initialized model instance implementing SubstitutionModel protocol
        
    Raises:
        ValueError: If the model name is not registered
        
    Examples:
        # Load default JTT model
        model = load_model("jtt")
        
        # Load model with custom configuration
        model = load_model("jtt", config=custom_config)
    """
    lname = name.lower()
    
    if lname not in _REGISTRY:
        available = list(_REGISTRY.keys())
        raise ValueError(
            f"Unknown substitution model: '{name}'. "
            f"Available models: {available}"
        )
    
    model_class = _REGISTRY[lname]
    
    try:
        return model_class(**kwargs)
    except Exception as e:
        raise ValueError(
            f"Failed to initialize model '{name}' with parameters {kwargs}: {str(e)}"
        ) from e


def list_available_models() -> List[str]:
    """Return a sorted list of all registered model names.
    
    Returns:
        List of available model names in lowercase
    """
    return sorted(_REGISTRY.keys())


def is_model_registered(name: str) -> bool:
    """Check if a model name is registered.
    
    Args:
        name: Model name to check (case-insensitive)
        
    Returns:
        True if the model is registered, False otherwise
    """
    return name.lower() in _REGISTRY


def clear_registry() -> None:
    """Clear the model registry.
    
    This function is primarily intended for testing purposes to ensure
    a clean state between test runs.
    
    Warning:
        This will remove all registered models, including built-in ones.
        Use with caution in production code.
    """
    global _REGISTRY
    _REGISTRY.clear()