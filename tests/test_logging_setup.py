# ABOUTME: Test logging setup functionality and fixes
# ABOUTME: Ensures that loggers are properly initialized and file handlers work correctly

import pytest
import tempfile
import os
import logging
from unittest.mock import patch

from simo.logsetup import configure_logging, get_logger


# Fixture to reset the idempotency guard before each test
@pytest.fixture(autouse=True)
def reset_logging_config():
    # Import the module to access the global
    import simo.logsetup as logsetup
    logsetup._CONFIGURED = False
    yield
    logsetup._CONFIGURED = False


# This context manager is key to solving the pytest handler issue
@pytest.fixture
def isolated_logging():
    root = logging.getLogger()
    original_handlers = root.handlers[:]
    root.handlers.clear()
    yield
    root.handlers = original_handlers


def test_configure_logging_creates_file_handlers(isolated_logging):
    """
    Test that configure_logging creates file handlers that can write to log files.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = os.path.join(tmpdir, "test.log")

        configure_logging(level="INFO", to_file=True, file_path=log_file)

        logger = get_logger("test_module")
        test_message = "Test message for logging setup"
        logger.info(test_message)

        logging.shutdown()

        assert os.path.exists(log_file)
        with open(log_file, 'r') as f:
            content = f.read()
            assert test_message in content
            assert "test_module" in content


def test_configure_logging_handler_verification(isolated_logging):
    """
    Test that configure_logging properly attaches handlers.

    Note: We check for presence of expected handlers rather than exact count,
    since configure_logging no longer clears existing handlers (to support
    library integration without destroying application handlers).
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = os.path.join(tmpdir, "test.log")
        configure_logging(level="INFO", to_file=True, file_path=log_file)

        root_logger = logging.getLogger()
        # Check that expected handlers are present (not exact count)
        assert any(isinstance(h, logging.StreamHandler) for h in root_logger.handlers)
        assert any(isinstance(h, logging.FileHandler) for h in root_logger.handlers)


def test_configure_logging_file_permission_error(isolated_logging):
    """
    Test that configure_logging handles file permission errors gracefully.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        readonly_dir = os.path.join(tmpdir, "readonly")
        os.makedirs(readonly_dir)
        os.chmod(readonly_dir, 0o444)
        log_file = os.path.join(readonly_dir, "test.log")

        with patch.object(logging.getLogger(), 'warning') as mock_warning:
            try:
                configure_logging(level="INFO", to_file=True, file_path=log_file)
                mock_warning.assert_called_once()
                call_args = mock_warning.call_args[0]
                assert "log_file_attach_failed" in call_args[0]
            finally:
                os.chmod(readonly_dir, 0o755)


def test_configure_logging_disable_file_logging(isolated_logging):
    """
    Test that configure_logging works correctly when file logging is disabled.

    Note: We check for presence of StreamHandler rather than exact count,
    since configure_logging no longer clears existing handlers.
    """
    configure_logging(level="INFO", to_file=False)
    root_logger = logging.getLogger()
    # Check that a StreamHandler is present, but no FileHandler
    assert any(isinstance(h, logging.StreamHandler) for h in root_logger.handlers)
    assert not any(isinstance(h, logging.FileHandler) for h in root_logger.handlers)


def test_logger_creation_after_setup(isolated_logging):
    """
    Test that loggers created after configure_logging have proper handlers.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        log_file = os.path.join(tmpdir, "test.log")
        configure_logging(level="INFO", to_file=True, file_path=log_file)

        logger = get_logger("test_module_after_setup")
        test_message = "Message from logger created after setup"
        logger.info(test_message)

        logging.shutdown()

        assert os.path.exists(log_file)
        with open(log_file, 'r') as f:
            content = f.read()
            assert test_message in content
