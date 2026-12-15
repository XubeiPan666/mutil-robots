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
from .phases import CONTROLLERS
from .rollout import RESOLUTIONS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--wrist-camera", action="store_true")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--resolutions", nargs="+", choices=RESOLUTIONS)
    p.add_argument("--gpus", nargs="+", required=True)
    p.add_argument("--r1-port", type=int, action="append", help="Repeat to distribute workers across local services")
    p.add_argument("--r1-prefix", type=int, default=10)
    p.add_argument("--r1-controller", choices=CONTROLLERS, default="legacy")
    args = p.parse_args()
    if args.r1_port is None and args.r1_controller != "legacy":
        p.error("--r1-controller requires --r1-port")
    if args.r1_port is not None:
        if args.wrist_camera or args.resolutions or any(not 1 <= port <= 65535 for port in args.r1_port):
            p.error("Use the training cameras and a valid local R1 port")
        if not 1 <= args.r1_prefix <= 50 or len(args.r1_port) > len(args.gpus):
            p.error("Use prefix 1..50 and at least one simulator per service")
        args.root = args.root / ("r1" if args.r1_controller == "legacy" else "r1_acg")
    if len(set(args.gpus)) != len(args.gpus):
        p.error("Duplicate devices")
    sizes = args.resolutions or [RESOLUTIONS[0]]
    if len(set(sizes)) != len(sizes):
        p.error("Duplicate resolutions")
    parent = args.root.resolve() / ("wrist" if args.wrist_camera else "")
    roots = {size: parent / (size if args.resolutions or args.wrist_camera else "") /
             ("smoke" if args.smoke else "live") / str(args.seed) for size in sizes}
    for root in roots.values():
        root.mkdir(parents=True, exist_ok=True)
    tasks = queue.Queue()
    for name in TASKS:
        for size, root in roots.items():
            if not list((root / name).glob("attempt-*/episode/metrics.json")):
                tasks.put((name, size))

    def worker(uuid):
        if args.r1_port:
            port = args.r1_port[args.gpus.index(uuid) % len(args.r1_port)]
            print(f"ROUTE {uuid} -> {port}", flush=True)
        while True:
            try:
                task, size = tasks.get_nowait()
            except queue.Empty:
                return
            directory = roots[size] / task
            directory.mkdir(exist_ok=True)
            attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=directory))
            cmd = [sys.executable, "-u", "-m", "r1_gpt6.robofactory.rollout", task,
                   str(attempt / "episode"), "--seed", str(args.seed), "--resolution", size]
            if args.r1_port is not None:
                cmd.extend(["--r1-port", str(port), "--r1-prefix", str(args.r1_prefix),
                            "--r1-controller", args.r1_controller])
            if args.smoke:
                cmd.append("--smoke")
            if args.wrist_camera:
                cmd.append("--wrist-camera")
            print(f"START {task} {size} {uuid}", flush=True)
            with (attempt / "run.log").open("w") as log:
                result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid))
            status = "ERROR" if result.returncode else "DONE"
            print(f"{status} {task} {size} {result.returncode}", flush=True)

    with ThreadPoolExecutor(len(args.gpus)) as pool:
        list(pool.map(worker, args.gpus))
    metrics = [json.loads(f.read_text()) for root in roots.values()
               for f in root.glob("*/attempt-*/episode/metrics.json")]
    print("complete", len(metrics), "success", sum(m["success"] for m in metrics))
    if len(metrics) != len(TASKS) * len(sizes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
