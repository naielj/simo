# ABOUTME: Shared pytest fixtures for the test suite
# Provides registry isolation and other cross-test utilities

import pytest

from simo.models.registry import _REGISTRY


@pytest.fixture
def clean_model_registry():
    """Save and restore model registry state around a test.

    Use this fixture in tests that register custom models or call
    clear_registry(). The fixture snapshots the registry before the test
    and restores it afterward, avoiding the need for importlib.reload().
    """
    saved = dict(_REGISTRY)
    yield _REGISTRY
    _REGISTRY.clear()
    _REGISTRY.update(saved)
