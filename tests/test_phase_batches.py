import json
import sys
from types import SimpleNamespace

from r1_gpt6 import generate_batch, rollout
from r1_gpt6.robofactory import batch


def test_r1_batch_does_not_reuse_gpt_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(rollout.R1Client, "health_check", lambda self: {"checkpoint": "test-r1"})
    jobs = []

    async def collect(episodes, settings, *args):
        jobs.extend(episodes)
        assert settings["reviewer"] is None and settings["stage"] == "baseline"

    monkeypatch.setattr(generate_batch, "run_batch", collect)
    monkeypatch.setattr(sys, "argv", ["batch", "--output", str(tmp_path), "--stage", "baseline"])
    generate_batch.main()
    assert len(jobs) == 460 and {job[2] for job in jobs} == set(range(1000, 1020))
    seed = jobs[0][-1]
    episode = seed / "attempt-1" / "episode"
    episode.mkdir(parents=True)
    path = episode / "metrics.json"
    for stage in ("generate", "tool_call", "baseline"):
        path.write_text(json.dumps(dict(stage=stage, task_success=False, r1_predictions=1)))
        assert (generate_batch.completed(seed, "baseline") is not None) == (stage == "baseline")


def test_rf_rules_budget_reaches_rollout(tmp_path, monkeypatch):
    def simulate(cmd, **kwargs):
        assert cmd[cmd.index("--r1-controller") + 1] == "acg"
        assert cmd[cmd.index("--max-sim-steps") + 1] == "4000"
        episode = tmp_path / "r1_acg/steps_4000/live/1000/PassShoe"
        output = next(episode.glob("attempt-*")) / "episode"
        output.mkdir()
        (output / "metrics.json").write_text(json.dumps(dict(success=True)))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(batch.subprocess, "run", simulate)
    monkeypatch.setattr(sys, "argv", ["batch", str(tmp_path), "--gpus", "gpu", "--case", "PassShoe:1000",
                                      "--r1-port", "6000", "--r1-controller", "acg", "--max-sim-steps", "4000"])
    batch.main()
