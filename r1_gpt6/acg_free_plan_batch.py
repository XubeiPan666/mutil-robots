"""Run the free-planning ACG-Bench matrix with the shared R1 service."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path

from .tasks import TASKS


def completed(directory: Path) -> bool:
    return any(
        isinstance(json.loads(path.read_text()).get("task_success"), bool)
        for path in directory.glob("attempt-*/episode/metrics.json")
    )


async def run_one(args, task: str, condition: str, seed: int, worker_id: int) -> None:
    directory = args.output / task / condition / str(seed)
    if completed(directory):
        return
    directory.mkdir(parents=True, exist_ok=True)
    for retry in range(args.retries):
        attempt = Path(tempfile.mkdtemp(prefix=f"attempt-{retry}-", dir=directory))
        episode = attempt / "episode"
        command = [
            args.python,
            "-u",
            "-m",
            "r1_gpt6.rollout",
            "--stage",
            "plan_correct",
            "--task",
            task,
            "--condition",
            condition,
            "--reviewer",
            "codex",
            "--seed",
            str(seed),
            "--max-sim-steps",
            str(args.max_sim_steps),
            "--max-waypoints",
            str(args.max_waypoints),
            "--port",
            str(args.r1_port),
            "--output",
            str(episode),
        ]
        env = os.environ.copy()
        env.update(
            PYTHONNOUSERSITE="1",
            PYTHONPATH=str(args.research_root),
            R1_GPT_MODEL=args.model,
            R1_GPT_EFFORT=args.effort,
            HTTP_PROXY=args.proxy,
            HTTPS_PROXY=args.proxy,
            ALL_PROXY=args.proxy,
            NO_PROXY="",
            no_proxy="",
            CUDA_VISIBLE_DEVICES=args.gpus[worker_id],
        )
        if args.worker_bin:
            env["PATH"] = f"{args.worker_bin.format(worker=worker_id)}:{env.get('PATH', '')}"
        log_path = attempt / "run.log"
        print(
            f"START {task} {condition} {seed} worker={worker_id} retry={retry}",
            flush=True,
        )
        with log_path.open("w", encoding="utf8") as log:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=args.research_root,
                env=env,
                stdout=log,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
            await process.wait()
        if completed(directory):
            print(f"DONE {task} {condition} {seed} retry={retry}", flush=True)
            return
        print(f"RETRY {task} {condition} {seed} retry={retry}", flush=True)
    print(f"ERROR {task} {condition} {seed}", flush=True)


async def worker(args, worker_id: int, queue: asyncio.Queue) -> None:
    while True:
        try:
            task, condition, seed = queue.get_nowait()
        except asyncio.QueueEmpty:
            return
        try:
            await run_one(args, task, condition, seed, worker_id)
        finally:
            queue.task_done()


async def main_async(args) -> None:
    queue = asyncio.Queue()
    for task, config in TASKS.items():
        for condition in config.conditions:
            for seed in range(args.first_seed, args.first_seed + args.episodes):
                queue.put_nowait((task, condition, seed))
    await asyncio.gather(*(worker(args, i, queue) for i in range(args.workers)))
    await queue.join()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--python", default="python")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--gpus", nargs="+", required=True)
    parser.add_argument("--worker-bin", default="")
    parser.add_argument("--proxy", default="http://127.0.0.1:7897")
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--r1-port", type=int, default=20011)
    parser.add_argument("--max-sim-steps", type=int, default=4000)
    parser.add_argument("--max-waypoints", type=int, default=4000)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()
    if args.workers > len(args.gpus):
        parser.error("workers cannot exceed the number of GPU IDs")
    args.output.mkdir(parents=True, exist_ok=True)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
