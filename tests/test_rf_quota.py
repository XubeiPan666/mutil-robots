from pathlib import Path
from types import SimpleNamespace

import pytest

from r1_gpt6.robofactory.subscription import check_account, check_tier
from scripts.robofactory import when_full as gate


def test_quota_requires_current_full_week():
    week = dict(windowDurationMins=10080, usedPercent=0, resetsAt=101)
    short = dict(week, windowDurationMins=300)
    assert gate.full([week], 100)
    assert gate.full([short, week], 100)
    for rows in ([], [short], [week, week], [dict(week, usedPercent=86)], [dict(week, resetsAt=100)],
                 [dict(week, usedPercent=None)], [week, dict(short, usedPercent=5)]):
        assert not gate.full(rows, 100)


def test_account_and_speed():
    config = dict(features=dict(fast_mode=False), service_tier=None)
    check_tier(config)
    for bad in ({}, dict(config, service_tier="priority"), dict(config, features=dict(fast_mode=True))):
        with pytest.raises(RuntimeError):
            check_tier(bad)
    pin = check_account(dict(type="chatgpt", email="test@example.org"))
    for account in (dict(type="apiKey"), dict(type="chatgpt", email="other@example.org")):
        with pytest.raises(RuntimeError):
            check_account(account, pin)


def test_one_shot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = dict(r1="5", sim=["6", "7"], commit="test")
    week = dict(windowDurationMins=10080, usedPercent=86, resetsAt=2**33)
    calls = []

    def spawn(kind, device, args, log):
        calls.append((kind, device, args))
        if kind == "r1":
            Path(args[-1]).write_text("41000")
        return SimpleNamespace(pid=1, poll=lambda: None, wait=lambda **kw: 0, terminate=lambda: None)

    monkeypatch.setattr(gate, "verify", lambda s: None)
    monkeypatch.setattr(gate, "read_quota", lambda expected: ("pin", [week]))
    monkeypatch.setattr(gate, "spawn", spawn)
    monkeypatch.setattr(gate.shutil, "disk_usage", lambda path: SimpleNamespace(free=100 * 2**30))
    monkeypatch.setattr(gate.os, "environ", dict(gate.os.environ))
    monkeypatch.setattr(gate, "free", lambda devices: True)
    gate.tick(spec, "bind")
    gate.tick(spec, "run")
    week["usedPercent"] = 0
    Path("PAUSE").touch()
    gate.tick(spec, "run")
    Path("PAUSE").unlink()
    monkeypatch.setattr(gate, "free", lambda devices: False)
    gate.tick(spec, "run")
    assert not calls
    monkeypatch.setattr(gate, "free", lambda devices: True)
    gate.tick(spec, "run")
    gate.tick(spec, "run")
    assert [c[:2] for c in calls] == [("r1", "5"), ("independent", ""), ("joint_context", "")]
    for mode, _, args in calls[1:]:
        assert args[args.index("--review-context") + 1] == mode
        assert args[args.index("--gpus") + 1:args.index("--case")] == ["6", "7"]
        cases = [args[i+1] for i, arg in enumerate(args) if arg == "--case"]
        assert len(cases) == 60
        assert set(cases) == {f"{task}:{seed}" for task in ("LiftBarrier", "CameraAlignment", "TakePhoto")
                              for seed in range(1000, 1020)}
        assert args[args.index("--max-sim-steps") + 1] == "4000"
