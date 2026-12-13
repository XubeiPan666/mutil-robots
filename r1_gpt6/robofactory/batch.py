"""One isolated process per episode, one worker per selected 3090."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile

from .tasks import TASKS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--gpus", nargs="+", required=True)
    args = p.parse_args()
    if len(set(args.gpus)) != len(args.gpus):
        p.error("Duplicate devices")
    root = args.root.resolve() / ("smoke" if args.smoke else "live") / str(args.seed)
    root.mkdir(parents=True, exist_ok=True)
    tasks = queue.Queue()
    for name in TASKS:
        if not list((root / name).glob("attempt-*/episode/metrics.json")):
            tasks.put(name)

    def worker(uuid):
        while True:
            try:
                task = tasks.get_nowait()
            except queue.Empty:
                return
            directory = root / task
            directory.mkdir(exist_ok=True)
            attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=directory))
            cmd = [sys.executable, "-u", "-m", "r1_gpt6.robofactory.rollout", task,
                   str(attempt / "episode"), "--seed", str(args.seed)]
            if args.smoke:
                cmd.append("--smoke")
            print("START", task, uuid, flush=True)
            with (attempt / "run.log").open("w") as log:
                result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid))
            print("ERROR" if result.returncode else "DONE", task, result.returncode, flush=True)

    with ThreadPoolExecutor(len(args.gpus)) as pool:
        list(pool.map(worker, args.gpus))
    metrics = [json.loads(f.read_text()) for f in root.glob("*/attempt-*/episode/metrics.json")]
    print("complete", len(metrics), "success", sum(m["success"] for m in metrics))
    if len(metrics) != len(TASKS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
