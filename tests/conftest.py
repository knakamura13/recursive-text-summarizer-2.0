import os
import socket
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
import logging

import pytest

from tests.support.network_guard import (
    OfflineNetworkError,
    deny_network_access,
)


# Command-line runs record into the web app's database by default. Point the
# data directory at a temporary folder before any test module is imported, so
# no test (or subprocess it starts) can reach the real user database.
# Importing summarizer_web.main opens the database at import time, so this
# must hold during collection, not only inside tests.
SESSION_DATA_DIR = tempfile.mkdtemp(prefix="summarizer-test-data-")
os.environ["SUMMARIZER_DATA_DIR"] = SESSION_DATA_DIR


@pytest.fixture(autouse=True)
def isolate_web_data_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    # Each test gets its own data directory; tests that need a specific one
    # set SUMMARIZER_DATA_DIR again.
    monkeypatch.setenv("SUMMARIZER_DATA_DIR", str(tmp_path_factory.mktemp("web-data")))


@contextmanager
def isolated_root_logging() -> Generator[None, None, None]:
    root_logger = logging.getLogger()
    original_handlers = list(root_logger.handlers)
    original_level = root_logger.level
    try:
        yield
    finally:
        new_handlers = [
            handler
            for handler in root_logger.handlers
            if handler not in original_handlers
        ]
        for handler in new_handlers:
            root_logger.removeHandler(handler)
            handler.close()
        root_logger.handlers[:] = original_handlers
        root_logger.setLevel(original_level)


@pytest.fixture(autouse=True)
def isolate_root_logging() -> Generator[None, None, None]:
    with isolated_root_logging():
        yield


@pytest.fixture(autouse=True)
def disable_network_access(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[None, None, None]:
    monkeypatch.setattr(socket, "create_connection", deny_network_access)
    monkeypatch.setattr(socket.socket, "connect", deny_network_access)
    yield


@pytest.fixture(autouse=True)
def isolate_ollama_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    # Counter resolution reads the local Ollama model store; keep it empty so
    # results never depend on the models installed on this machine.
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path_factory.mktemp("ollama-models")))
