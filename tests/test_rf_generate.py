import pytest

from r1_gpt6.robofactory.generate import schema, validate


@pytest.mark.parametrize("n", range(1, 5))
def test_multiarm(n):
    row = [0, 0, .1, .99, 0, 0, 0, -1] * n
    assert schema(n, 50)["properties"]["points"]["items"]["maxItems"] == len(row)
    assert validate([row] * 50, n, 50)[0, -1, 3] == 1
    for bad in ([row] * 51, [row[:-1]], [row[:-1] + [2]], [row[:-1] + [float("nan")]]):
        with pytest.raises(ValueError):
            validate(bad, n, 50)


def test_resolution_queue_resume(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from r1_gpt6.robofactory import batch

    sizes = ["640x480", "1280x720", "1920x1080"]
    monkeypatch.setattr(sys, "argv", ["batch", str(tmp_path), "--gpus", "gpu", "--resolutions", *sizes])
    calls = []

    def fake_run(cmd, **kwargs):
        size = cmd[cmd.index("--resolution") + 1]
        path = Path(cmd[5])
        root = tmp_path / "wrist" if "--wrist-camera" in cmd else tmp_path
        if "--acg-wrist" in cmd:
            assert cmd[cmd.index("--max-sim-steps") + 1] == "4000"
            root = tmp_path / "acg_wrist" / "steps_4000"
        assert path.is_relative_to(root / size / "live" / "1000" / cmd[4])
        path.mkdir()
        (path / "metrics.json").write_text('{"success":false}')
        calls.append((cmd[4], size))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(batch.subprocess, "run", fake_run)
    batch.main()
    batch.main()
    assert len(calls) == len(set(calls)) == 33
    calls.clear()
    sys.argv.extend(["320x240", "--wrist-camera"])
    batch.main()
    batch.main()
    assert len(calls) == len(set(calls)) == 44
    calls.clear()
    sys.argv[:] = ["batch", str(tmp_path), "--gpus", "gpu", "--acg-wrist", "--max-sim-steps", "4000"]
    batch.main()
    batch.main()
    assert len(calls) == len(set(calls)) == 11
    assert {size for _, size in calls} == {"320x240"}
    for extra in (["--wrist-camera"], ["--max-sim-steps", "0"], ["--r1-port", "6000"]):
        monkeypatch.setattr(sys, "argv", sys.argv[:7] + extra)
        with pytest.raises(SystemExit, match="2"):
            batch.main()


def test_wrist_variant_restores_registration(monkeypatch):
    import sys
    from types import SimpleNamespace
    from r1_gpt6.robofactory import wrist_camera as wc

    class Original:
        _default_sensor_configs = ["head_camera"]
        agent = object()

    spec = SimpleNamespace(cls=Original)
    registry = {"demo": spec}
    monkeypatch.setitem(sys.modules, "mani_skill.utils.registration", SimpleNamespace(REGISTERED_ENVS=registry))
    monkeypatch.setattr(wc, "wrist_configs", lambda agent, size, acg: ["wrist_camera_agent0"])
    with pytest.raises(RuntimeError):
        with wc.sensor_variant("demo", {}, True):
            assert set(registry["demo"].cls()._default_sensor_configs) == wc.camera_names(1, True)
            raise RuntimeError("simulator failed")
    assert registry["demo"] is spec
    assert set(spec.cls()._default_sensor_configs) == wc.camera_names(1, False)


def test_reject_early_truncation():
    from types import SimpleNamespace
    from r1_gpt6.robofactory.rollout import episode_limit

    base = object()
    inner = SimpleNamespace(env=base, _max_episode_steps=200)
    env = SimpleNamespace(env=inner, unwrapped=base, _max_episode_steps=4000)
    with pytest.raises(RuntimeError, match="200"):
        episode_limit(env, "StackCube", 4000)
    inner._max_episode_steps = 4000
    assert episode_limit(env, "StackCube", 4000) == 4000
