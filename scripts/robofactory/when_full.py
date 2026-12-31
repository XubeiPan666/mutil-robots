"""One-shot J1/J2 scheduler. Invoke under flock from a dedicated run directory."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from r1_gpt6.robofactory.subscription import read_quota
from scripts.robofactory.review_context_cases import command


ROOT = Path(__file__).resolve().parents[2]
WORK = Path("/data6/pxb/mutil-robots")
V2 = "pi05_robofactory_r1_atomic_v2"
CHECKPOINT = WORK / "checkpoints" / V2 / "R1-RoboFactory-11Tasks-A6000/29999"
UPSTREAM = WORK / "research/per-arm-replanning/robofactory-original/upstream"
MODES = ("independent", "joint_context")


def full(windows, now):
    weekly = [v for v in windows if v.get("windowDurationMins") == 10080]
    return (len(weekly) == 1 and all(
        type(v.get("usedPercent")) is int and v["usedPercent"] == 0
        and type(v.get("resetsAt")) is int and v["resetsAt"] > now
        for v in windows))


def update(state, **data):
    entry = dict(time=datetime.now().astimezone().isoformat(), state=state, **data)
    raw = json.dumps(entry) + "\n"
    with open("events.jsonl", "a") as log:
        log.write(raw)
    Path("status.tmp").write_text(raw)
    Path("status.tmp").replace("status.json")
    print(raw, flush=True)


def output(*args):
    return subprocess.check_output(args, text=True, timeout=25).strip()


def free(devices):
    rows = output("nvidia-smi", "--query-gpu=uuid,name,memory.used,utilization.gpu",
                  "--format=csv,noheader,nounits").splitlines()
    cards = {key: (name, int(mem), int(util)) for key, name, mem, util in (s.split(", ") for s in rows)}
    active = set(output("nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader").splitlines())
    for key in devices:
        name, mem, util = cards[key]
        if key in active or mem >= 900 or util >= 10:
            return False
    return True


def verify(spec):
    if (output("git", "-C", str(ROOT), "rev-parse", "HEAD") != spec["commit"]
            or output("git", "-C", str(ROOT), "status", "--porcelain")):
        raise RuntimeError("code")
    if (not (CHECKPOINT / "params/_METADATA").is_file() or not UPSTREAM.is_dir()
            or not (WORK / "assets/robofactory_atomic_v2_h50/norm_stats.json").is_file()):
        raise RuntimeError("assets")
    if os.environ["CODEX_HOME"] != "/data6/pxb/codex-homes/suger":
        raise RuntimeError("account")
    cards = dict(x.split(", ", 1) for x in output(
        "nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader").splitlines())
    devices = [spec["r1"], *spec["sim"]]
    if (len(devices) != 3 or len(set(devices)) != 3 or spec["exclude"] in devices
            or cards[devices[0]] != "NVIDIA RTX A6000"
            or any(cards[x] != "NVIDIA GeForce RTX 3090" for x in devices[1:])):
        raise RuntimeError("GPU mapping")


def spawn(kind, device, args, log):
    service = kind == "r1"
    env = WORK / ("load_env.sh" if service else "load_eval_env.sh")
    paths = [ROOT, ROOT / "src", ROOT / "packages/openpi-client/src"] if service else [ROOT, UPSTREAM]
    script = ('set -e; source "$1"; cd "$2"; export PYTHONPATH="$3" CUDA_VISIBLE_DEVICES="$4"; '
              'unset OPENAI_API_KEY CODEX_API_KEY ALL_PROXY all_proxy; shift 4; exec "$@"')
    with log.open("a") as stream:
        return subprocess.Popen(["/bin/bash", "-c", script, "rf", str(env),
                                 str(ROOT if service else UPSTREAM), os.pathsep.join(map(str, paths)),
                                 device, *args], stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)


def stopped():
    return Path("PAUSE").exists() or Path("started.json").exists()


def launch(spec, identity):
    os.environ.update(RF_ACCOUNT_DIGEST=identity, RF_CODEX_RECOVERY="1", RF_R1_CONFIG=V2,
                      R1_GPT_MODEL="gpt-6.2-sol", R1_GPT_EFFORT="high", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    directory = Path.cwd()
    portfile = directory / ("port-" + str(time.time_ns()))
    update("loading_r1")
    service = spawn("r1", spec["r1"], ["python", "-u", "-m", "r1_gpt6.robofactory.serve_r1",
                                        str(CHECKPOINT), str(portfile)], directory / "r1.log")
    workers = {}
    try:
        deadline = time.monotonic() + 480
        while not portfile.exists():
            if stopped():
                return
            if service.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("service")
            time.sleep(3)
        port = int(portfile.read_text())
        # No simulation has been submitted yet. Recheck quota after model loading.
        _, windows = read_quota(identity)
        if not full(windows, time.time()) or not free(spec["sim"]) or service.poll() is not None or stopped():
            update("waiting_after_preload")
            return
        commands = {mode: command(directory / "results", mode, port, spec["sim"], 20) for mode in MODES}
        with open("started.json", "x") as out:
            json.dump(dict(time=time.time(), service=service.pid, commands=commands, commit=spec["commit"],
                           account="suger", model="gpt-6.2-sol", effort="high", speed="standard",
                           checkpoint=str(CHECKPOINT), windows=windows), out, indent=2)
        for mode, args in commands.items():
            workers[mode] = spawn(mode, "", args, directory / (mode + ".log"))
        update("running", service=service.pid, workers={k: p.pid for k, p in workers.items()})
        codes = {k: p.wait() for k, p in workers.items()}
        update("finished" if not any(codes.values()) else "needs_inspection", exit_codes=codes)
    finally:
        for p in workers.values():
            p.wait()
        if service.poll() is None:
            service.terminate()
            try:
                service.wait(timeout=30)
            except subprocess.TimeoutExpired:
                service.kill()
                service.wait()


def tick(spec, mode):
    if stopped():
        return
    verify(spec)
    pin = Path("account.digest")
    expected = None if mode == "bind" else pin.read_text().strip()
    if mode != "bind" and not expected:
        raise RuntimeError("account")
    identity, windows = read_quota(expected)
    if mode == "bind":
        with pin.open("x") as out:
            out.write(identity)
    ready = full(windows, time.time())
    public = [{k: w.get(k) for k in ("usedPercent", "windowDurationMins", "resetsAt")} for w in windows]
    if mode != "run":
        update("checked", ready=ready, windows=public)
    elif not ready:
        update("waiting_for_full_quota", windows=public)
    elif shutil.disk_usage(".").free < 30 * 2**30:
        update("waiting_for_disk")
    elif not free([spec["r1"], *spec["sim"]]):
        update("waiting_for_gpus")
    elif not stopped():
        launch(spec, identity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["bind", "check", "run"])
    arg = parser.parse_args()
    try:
        tick(json.loads(Path("setup.json").read_text()), arg.mode)
    except Exception as exc:
        # Never serialize RPC exceptions, account metadata, or environment variables.
        reason = str(exc) if str(exc) in ("code", "assets", "account", "GPU mapping", "service",
                                         "Subscription identity changed", "Cannot verify standard speed") else type(exc).__name__
        update("needs_inspection" if Path("started.json").exists() else "check_failed", cause=reason)
        sys.exit(1)
