"""Tests for the fault switches used to create a bad build."""
import json
import random

import faults
from faults import Faults


def test_all_off_by_default():
    f = Faults()
    assert not f.any_enabled
    assert not f.should_fail()
    assert f.extra_latency_s() == 0


def test_load_from_file(tmp_path):
    path = tmp_path / "faults.json"
    path.write_text(json.dumps({"error_rate": 0.25, "extra_latency_ms": 150, "delay_seconds": 30}))
    assert faults.load(path) == Faults(error_rate=0.25, extra_latency_ms=150, delay_seconds=30)


def test_missing_file_means_no_faults(tmp_path):
    assert faults.load(tmp_path / "nope.json") == Faults()


def test_env_overrides_file(tmp_path, monkeypatch):
    path = tmp_path / "faults.json"
    path.write_text(json.dumps({"error_rate": 0.1}))
    monkeypatch.setenv("FAULT_ERROR_RATE", "0.9")
    assert faults.load(path).error_rate == 0.9


def test_values_are_clamped(tmp_path):
    path = tmp_path / "faults.json"
    path.write_text(json.dumps({"error_rate": 5, "extra_latency_ms": -10, "delay_seconds": -1}))
    assert faults.load(path) == Faults(error_rate=1.0, extra_latency_ms=0, delay_seconds=0)


def test_error_rate_is_roughly_respected():
    f = Faults(error_rate=0.3)
    rng = random.Random(42)
    failures = sum(f.should_fail(rng) for _ in range(10_000))
    assert 2_700 < failures < 3_300


def test_delay_keeps_faults_off_until_uptime_reached():
    f = Faults(error_rate=1.0, delay_seconds=240)
    start = faults._STARTED_AT
    assert not f.active(now=start + 10)      # still inside the canary window
    assert f.active(now=start + 241)         # later: the delayed bug wakes up
