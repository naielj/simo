"""Preset configuration loader for CLI.

Loads YAML preset files from the presets/ directory and provides them
as default_map dictionaries for Click commands.
"""

from pathlib import Path
from typing import Any

import yaml


PRESETS_DIR = Path(__file__).parent / "presets"


class PresetError(Exception):
    """Raised when a preset cannot be loaded."""


def get_preset_path(name: str) -> Path:
    """Get the path to a preset file.

    Args:
        name: Preset name (without .yaml extension)

    Returns:
        Path to the preset YAML file

    Raises:
        PresetError: If the preset does not exist
    """
    preset_path = PRESETS_DIR / f"{name}.yaml"
    if not preset_path.exists():
        available = list_presets()
        raise PresetError(
            f"Unknown preset: '{name}'. Available presets: {', '.join(available)}"
        )
    return preset_path


def load_preset(name: str) -> dict[str, Any]:
    """Load preset YAML and return as dict.

    Args:
        name: Preset name (without .yaml extension)

    Returns:
        Dictionary of preset parameters suitable for Click's default_map

    Raises:
        PresetError: If the preset cannot be loaded
    """
    preset_path = get_preset_path(name)
    try:
        with open(preset_path, "r") as f:
            data = yaml.safe_load(f)
            return data if data else {}
    except yaml.YAMLError as e:
        raise PresetError(f"Invalid YAML in preset '{name}': {e}") from e


def list_presets() -> list[str]:
    """Return available preset names.

    Returns:
        List of preset names (without .yaml extension), sorted alphabetically
    """
    if not PRESETS_DIR.exists():
        return []
    return sorted(p.stem for p in PRESETS_DIR.glob("*.yaml"))


def get_preset_description(name: str) -> str:
    """Extract the description comment from a preset file.

    Args:
        name: Preset name (without .yaml extension)

    Returns:
        Description string from the first comment line, or empty string
    """
    preset_path = get_preset_path(name)
    with open(preset_path, "r") as f:
        first_line = f.readline().strip()
        if first_line.startswith("#"):
            return first_line[1:].strip()
    return ""
