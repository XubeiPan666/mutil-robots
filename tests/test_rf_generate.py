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
        assert path.is_relative_to(tmp_path / size / "live" / "1000" / cmd[4])
        path.mkdir()
        (path / "metrics.json").write_text('{"success":false}')
        calls.append((cmd[4], size))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(batch.subprocess, "run", fake_run)
    batch.main()
    batch.main()
    assert len(calls) == len(set(calls)) == 33
