"""Shared test setup.

* Trains the real model once if it is missing (fresh Jenkins checkout).
* `client`: the FastAPI app running in memory (startup/shutdown included).
* `logs`:   captures the JSON log lines the app writes.
* `faults`: temporarily switch fault injection on for one test.
"""
import json
import logging

import pytest
from fastapi.testclient import TestClient

import config
import train

if not config.MODEL_PATH.exists():
    train.main()

import faults as faults_mod  # noqa: E402  (after training)
import main  # noqa: E402
from logging_json import JsonFormatter, get_logger  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(main.app) as c:  # "with" runs the startup that loads the model
        yield c


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.setFormatter(JsonFormatter())
        self.lines: list[dict] = []

    def emit(self, record):
        self.lines.append(json.loads(self.format(record)))


@pytest.fixture
def logs():
    handler = _Capture()
    logger = get_logger()
    logger.addHandler(handler)
    yield handler.lines
    logger.removeHandler(handler)


@pytest.fixture
def faults():
    """Usage: faults(error_rate=1.0) inside a test; restored afterwards."""
    original = main.state.faults

    def set_faults(**kwargs):
        main.state.faults = faults_mod.Faults(**kwargs)

    yield set_faults
    main.state.faults = original
