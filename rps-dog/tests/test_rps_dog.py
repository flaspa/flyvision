"""Smoke test: --mock (recorded test photos instead of the camera, simulated dog)."""

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

import pytest
from rps_dog.cli import DATA
from rps_dog.flydeck import SPEC

pytestmark = pytest.mark.skipif(not (DATA / "train").is_dir(), reason="no rps_grove dataset")


def test_spec_is_valid():
    SPEC.validate()


def test_mock_trains_predicts_and_moves_the_dog():
    env = dict(os.environ, FLYDECK_STATUS="1")
    p = subprocess.Popen(
        [sys.executable, "-m", "rps_dog.cli", "--mock", "--http-port", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        url = None
        while url is None:
            line = p.stdout.readline()
            assert line, p.stderr.read()
            if line.startswith("FLYDECK ") and json.loads(line[8:])["event"] == "ready":
                url = json.loads(line[8:])["url"]
        state = lambda: json.loads(urllib.request.urlopen(url + "api/state").read())
        end, moves = time.monotonic() + 25, set()
        while time.monotonic() < end and len(moves) < 2:
            f = state()
            if f.get("move"):
                moves.add(f["move"])
            time.sleep(0.2)
        f = state()
        assert f["models"]["fly"]["photos"] == 240 and f["models"]["mlp"]["train_ms"] > 0
        assert f["pred"] in ("rock", "paper", "scissors", "none") and f["ms"] is not None
        assert moves, "the dog never moved"
        req = urllib.request.Request(url + "api/command", data=b'{"action":"mode","mode":"mlp"}')
        assert json.loads(urllib.request.urlopen(req).read())["ok"]
        p.send_signal(signal.SIGINT)
        out, _ = p.communicate(timeout=20)
        assert p.returncode == 0 and "dog resting" in out
    finally:
        if p.poll() is None:
            p.kill()
