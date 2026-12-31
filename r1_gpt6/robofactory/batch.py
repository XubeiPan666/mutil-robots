"""One isolated process per episode with configurable workers per simulator GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import time

from .tasks import TASKS
from .phases import CONTROLLERS
from .rollout import HYBRIDS, RESOLUTIONS, add_gpt_options, check_gpt_options


def parse_case(text):
    name, sep, seed = text.partition(":")
    if name not in TASKS or not sep or not seed.isdecimal() or int(seed) >= 2**32:
        raise argparse.ArgumentTypeError("Specify a known Task:seed pair")
    return name, int(seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--smoke", action="store_true")
    add_gpt_options(p)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--episodes", type=int, default=1, help="Consecutive seeds per task")
    p.add_argument("--case", action="append", type=parse_case, help="Explicit Task:seed pair, repeatable")
    p.add_argument("--retries", type=int, default=0, help="Retry unscored errors only")
    p.add_argument("--resolutions", nargs="+", choices=RESOLUTIONS)
    p.add_argument("--gpus", nargs="+", required=True)
    p.add_argument("--r1-port", type=int, action="append", help="Repeat to distribute workers across local services")
    p.add_argument("--r1-prefix", type=int)
    p.add_argument("--r1-controller", choices=[*CONTROLLERS, *HYBRIDS], default="legacy")
    p.add_argument("--workers-per-gpu", type=int, default=1)
    args = p.parse_args()
    check_gpt_options(p, args)
    hybrid = args.r1_controller in HYBRIDS
    if args.case and (len(set(args.case)) != len(args.case) or args.episodes != 1 or args.seed != 1000):
        p.error("Explicit cases must be unique and replace the seed range")
    if args.workers_per_gpu < 1:
        p.error("Workers per GPU must be positive")
    if args.episodes < 1 or args.retries < 0:
        p.error("Invalid episodes or retries")
    if args.r1_prefix is None:
        args.r1_prefix = 50 if hybrid else 10
    if hybrid and (args.smoke or args.r1_prefix != 50):
        p.error("Hybrid review requires live GPT and 50 R1 candidates")
    if args.r1_port is None and args.r1_controller != "legacy":
        p.error("--r1-controller requires --r1-port")
    if args.r1_port is not None:
        if args.resolutions or any(not 1 <= port <= 65535 for port in args.r1_port):
            p.error("Use the training cameras and a valid local R1 port")
        if not 1 <= args.r1_prefix <= 50 or len(args.r1_port) > len(args.gpus):
            p.error("Use prefix 1..50 and at least one simulator per service")
        args.root = args.root / (args.r1_controller if hybrid else {"legacy": "r1", "acg": "r1_acg"}[args.r1_controller])
    if args.sd == "off":
        args.root /= "without_sd"
    if args.jar == "off":
        args.root /= "without_jar"
    if args.review_context != "default":
        args.root /= args.review_context
    if len(set(args.gpus)) != len(args.gpus):
        p.error("Duplicate devices")
    sizes = args.resolutions or [RESOLUTIONS[0]]
    if len(set(sizes)) != len(sizes):
        p.error("Duplicate resolutions")
    camera_dir = "acg_wrist" if args.acg_wrist else "wrist" if args.wrist_camera else ""
    parent = args.root.resolve() / camera_dir
    if args.max_sim_steps is not None:
        parent /= f"steps_{args.max_sim_steps}"
    roots = {size: parent / (size if args.resolutions or camera_dir else "") /
             ("smoke" if args.smoke else "live") for size in sizes}
    for root in roots.values():
        root.mkdir(parents=True, exist_ok=True)
    tasks = queue.Queue()
    seeds = range(args.seed, args.seed + args.episodes)
    cases = args.case or [(name, seed) for seed in seeds for name in TASKS]
    if args.review_context != "default":
        from .rollout import EFFORT, MODEL, R1_CONFIG
        manifest = dict(review_context=args.review_context, model=MODEL, effort=EFFORT, policy=R1_CONFIG,
                        account="suger", speed="standard", cases=cases, controller=args.r1_controller, sd=args.sd, jar=args.jar,
                        max_sim_steps=args.max_sim_steps, prefix=args.r1_prefix, cameras=camera_dir,
                        resolutions=sizes, devices=args.gpus, workers_per_gpu=args.workers_per_gpu)
        with tempfile.NamedTemporaryFile(mode="w", dir=parent, prefix="manifest-", suffix=".json",
                                         delete=False) as stream:
            json.dump(manifest, stream, indent=2)
    for name, seed in cases:
        for size, root in roots.items():
            if not list((root / str(seed) / name).glob("attempt-*/episode/metrics.json")):
                tasks.put((name, size, seed))
    stop = parent / "stop"

    def worker(uuid):
        if args.r1_port:
            port = args.r1_port[args.gpus.index(uuid) % len(args.r1_port)]
            print(f"ROUTE {uuid} -> {port}", flush=True)
        while not stop.exists():
            try:
                task, size, seed = tasks.get_nowait()
            except queue.Empty:
                return
            directory = roots[size] / str(seed) / task
            directory.mkdir(parents=True, exist_ok=True)
            for retry in range(args.retries + 1):
                if stop.exists():
                    return
                if retry:
                    time.sleep(5 * retry)
                attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=directory))
                cmd = [sys.executable, "-u", "-m", "r1_gpt6.robofactory.rollout", task,
                       str(attempt / "episode"), "--seed", str(seed), "--resolution", size]
                if args.r1_port is not None:
                    cmd.extend(["--r1-port", str(port), "--r1-prefix", str(args.r1_prefix),
                                "--r1-controller", args.r1_controller])
                if args.sd == "off":
                    cmd.extend(["--sd", "off"])
                if args.jar == "off":
                    cmd.extend(["--jar", "off"])
                if args.review_context != "default":
                    cmd.extend(["--review-context", args.review_context])
                if args.smoke:
                    cmd.append("--smoke")
                if args.wrist_camera:
                    cmd.append("--wrist-camera")
                if args.acg_wrist:
                    cmd.append("--acg-wrist")
                if args.max_sim_steps is not None:
                    cmd.extend(["--max-sim-steps", str(args.max_sim_steps)])
                print(f"START {task} {seed} {size} {uuid}", flush=True)
                with (attempt / "run.log").open("w") as log:
                    result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid))
                status = "ERROR" if result.returncode or not (attempt / "episode/metrics.json").exists() else "DONE"
                print(f"{status} {task} {seed} {size} {result.returncode}", flush=True)
                if status == "DONE":
                    break
                tail = (attempt / "run.log").read_bytes()[-4096:].lower()
                if hybrid and any(x in tail for x in (b"usage limit", b"usage_limit", b"401 unauthorized",
                                                       b"rate_limit_exceeded", b"token_expired")):
                    stop.write_text(f"Check Codex limits or login for {task} {seed}")
                    return

    workers = args.gpus * args.workers_per_gpu
    with ThreadPoolExecutor(len(workers)) as pool:
        list(pool.map(worker, workers))
    metrics = [json.loads(f.read_text()) for root in roots.values()
               for name, seed in cases for f in (root / str(seed) / name).glob("attempt-*/episode/metrics.json")]
    print("complete", len(metrics), "success", sum(m["success"] for m in metrics))
    if len(metrics) != len(cases) * len(sizes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
