import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from r1_gpt6.robofactory import r1, rollout, serve_r1
from scripts.robofactory import a1_cases


def test_plan():
    checkpoint = Path(a1_cases.CONFIG) / "run" / "29999"
    plan = a1_cases.manifest(checkpoint, ["GPU-6", "GPU-7"])
    cmd = a1_cases.command(plan, "output", 41000)
    cases = [cmd[i+1] for i, item in enumerate(cmd) if item == "--case"]
    assert len(cases) == 80
    assert set(cases) == {f"{task}:{seed}" for task, (n, _) in r1.TASKS.items() if n >= 2
                          for seed in range(1000, 1010)}
    assert plan["policy"] == serve_r1.TASK_V2 and plan["speed"] == "standard"
    with pytest.raises(ValueError):
        a1_cases.manifest(Path(serve_r1.V2) / "run" / "29999", plan["gpus"])


@pytest.mark.parametrize("task", a1_cases.TASK_NAMES)
def test_prompts(task):
    n, goal = r1.TASKS[task]
    serve_r1.validate_task_prompts(task, n, [goal])
    serve_r1.validate_task_prompts(task, n, [goal]*n)
    with pytest.raises(ValueError):
        serve_r1.validate_task_prompts(task, n, [goal]*(n-1) + ["Wait."])


@pytest.mark.parametrize("change", [dict(config=serve_r1.V2), dict(checkpoint="other"),
                                    dict(expert_prompts=["Wait."])])
def test_reject_wrong_service(monkeypatch, change):
    monkeypatch.setattr(serve_r1, "CONFIG", serve_r1.TASK_V2)
    monkeypatch.setenv("RF_A1_CHECKPOINT", "29999")
    prompts = [r1.TASKS["LiftBarrier"][1]]
    reply = dict(actions=np.zeros((50, 1, 8)).tolist(), checkpoint="29999", expert_prompts=prompts,
                 config=serve_r1.TASK_V2, arm_indices=[1])
    reply.update(change)
    client = SimpleNamespace(post=lambda *a, **kw: SimpleNamespace(raise_for_status=lambda: None, json=lambda: reply))
    args = SimpleNamespace(seed=1000, task="LiftBarrier", r1_port=41000)
    with pytest.raises(ValueError, match="A1 expert"):
        r1.infer(client, args, np.zeros((2, 8)), np.zeros(1), prompts, 0, arm_indices=[1])


def test_standard_subscription(monkeypatch):
    calls = []
    monkeypatch.setenv("RF_ACCOUNT_DIGEST", hashlib.sha256(b"test@example.org").hexdigest())
    monkeypatch.setenv("CODEX_HOME", "/data6/pxb/codex-homes/suger")
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(rollout.Meter, "__init__", lambda self, args, cwd: calls.extend(args))
    cfg = dict(features=dict(fast_mode=False), service_tier=None)
    account = dict(type="chatgpt", email="test@example.org")
    monkeypatch.setattr(rollout.Meter, "request", lambda *a: dict(config=cfg, account=account))
    rpc = rollout.A1Meter(["codex", "app-server", "--stdio"], ".")
    assert calls[0].endswith("/codex-suger") and "features.fast_mode=false" in calls
    rpc.request("account/read", {}, 1)
    cfg["service_tier"] = "priority"
    with pytest.raises(RuntimeError):
        rpc.request("account/read", {}, 1)
    cfg["service_tier"] = None
    account["email"] = "other@example.org"
    with pytest.raises(RuntimeError):
        rpc.request("account/read", {}, 1)
