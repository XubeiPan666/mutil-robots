"""Run or report pure GPT or optional-R1 ACG-Bench episodes."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import signal
import sys
import tempfile

from .controller import write_json
from .reviewer import EFFORT, MODEL
from .tasks import TASKS


def completed(seed_dir, stage="generate"):
    for metrics in sorted(seed_dir.glob("attempt-*/episode/metrics.json")):
        result = json.loads(metrics.read_text(encoding="utf8"))
        matches = (result.get("stage") == "tool_call" if stage == "tool_call" else
                   result.get("stage") != "tool_call" and result.get("r1_predictions") == 0)
        if type(result.get("task_success")) is bool and matches:
            return result
    return None


async def run_batch(episodes, settings, workers, port=20011, gpus=None):
    slots = asyncio.Semaphore(workers)
    available = list(gpus or [None] * workers)
    stage = settings.get("stage", "generate")
    stopped = asyncio.Event()

    async def run_episode(task, condition, seed, seed_dir):
        async with slots:
            if stopped.is_set() or (seed_dir.parents[2] / "STOP").exists() or completed(seed_dir, stage) is not None:
                return
            seed_dir.mkdir(parents=True, exist_ok=True)
            attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=seed_dir))
            command = [
                sys.executable, "-u", "-m", "r1_gpt6.rollout", "--stage", stage, "--port", str(port),
                "--task", task, "--condition", condition, "--seed", str(seed),
                "--max-sim-steps", str(settings["max_sim_steps"]), "--reviewer", settings["reviewer"],
                "--output", str(attempt / "episode"),
            ]
            if stage == "tool_call":
                command.extend(["--scheduler", settings.get("scheduler", "gpt")])
            gpu = available.pop(0)
            env = dict(os.environ, ROBOFACTORY_TMP_DIR=str(attempt / "tmp"))
            if gpu:
                env["CUDA_VISIBLE_DEVICES"] = gpu
            with (attempt / "run.log").open("wb") as log:
                process = await asyncio.create_subprocess_exec(
                    *command, stdout=log, stderr=asyncio.subprocess.STDOUT, env=env,
                    start_new_session=os.name != "nt",
                )
                print(f"{task} {condition} {seed} started pid={process.pid} gpu={gpu}", flush=True)
                try:
                    code = await process.wait()
                except asyncio.CancelledError:
                    if process.returncode is None:
                        if os.name == "nt":
                            process.terminate()
                        else:
                            process.send_signal(signal.SIGINT)
                        try:
                            await asyncio.wait_for(process.wait(), timeout=10)
                        except asyncio.TimeoutError:
                            process.kill()
                            await process.wait()
                    raise
            available.append(gpu)
            if code:
                (attempt / "failed").write_text(str(code), encoding="utf8")
                error = attempt / "episode/error.json"
                if stage == "tool_call" and error.is_file():
                    detail = error.read_text(encoding="utf8").lower()
                    if any(key in detail for key in ("usage limit", "insufficient_quota", "not logged in")):
                        stopped.set()
                        print("Quota/login error. Stopped launching new episodes.", flush=True)
                    elif any(key in detail for key in ("timeout", "timed out", "websocket", "connection reset",
                                                       "connection closed", "routing failed", "stream disconnected")):
                        return True
            print(f"{task} {condition} {seed} exit={code}", flush=True)

    for _ in range(3):
        retry = await asyncio.gather(*(run_episode(*episode) for episode in episodes))
        episodes = [episode for episode, again in zip(episodes, retry) if again]
        if not episodes or stopped.is_set():
            break


def report(groups, seeds, stage="generate"):
    total = wins = failures = 0
    print(f"{'task':28} {'condition':12} {'scored':>8} {'success':>8} {'rate':>8} {'errors':>8} {'GPT/ep':>8}")
    for task, condition, group_dir in groups:
        results = []
        errors = 0
        for seed in seeds:
            seed_dir = group_dir / str(seed)
            result = completed(seed_dir, stage)
            if result is None:
                errors += int(any(seed_dir.glob("attempt-*/failed")))
            else:
                results.append(result)
        successes = sum(result["task_success"] for result in results)
        total += len(results)
        wins += successes
        failures += errors
        scored = f"{len(results)}/{len(seeds)}"
        rate = f"{successes / len(results):.1%}" if results else "--"
        calls = f"{sum(result['gpt_calls'] for result in results) / len(results):.1f}" if results else "--"
        print(f"{task:28} {condition:12} {scored:>8} {successes:8} {rate:>8} {errors:8} {calls:>8}")
    print(f"Total {total}/{len(groups)*len(seeds)}, success={wins}, errors={failures}, "
          + (f"rate={wins/total:.1%}" if total else "rate=--"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--conditions", nargs="+", choices=["indomain", "reorder", "sync", "syncreorder"])
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--episodes", type=int, default=20, help="Episodes per task and condition")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stage", choices=["generate", "tool_call"], default="generate")
    parser.add_argument("--scheduler", choices=["gpt", "acg"], default="gpt",
                        help="Source of current R1 instructions in tool_call")
    parser.add_argument("--port", type=int, default=20011)
    parser.add_argument("--gpus", nargs="+", help="One visible CUDA UUID per worker")
    parser.add_argument("--max-sim-steps", type=int, default=4000)
    parser.add_argument("--reviewer", choices=["codex", "api"], default="codex")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.scheduler == "acg" and args.stage != "tool_call":
        parser.error("--scheduler acg requires --stage tool_call")
    root = args.output.resolve()
    manifest = root / "batch.json"
    if args.report_only:
        settings = json.loads(manifest.read_text(encoding="utf8"))
    else:
        if args.gpus and args.workers != len(args.gpus):
            parser.error("Supply one GPU per worker")
        if args.stage == "tool_call" and args.reviewer != "codex":
            parser.error("tool_call requires Codex")
        if min(args.episodes, args.workers, args.max_sim_steps) < 1:
            parser.error("episodes, workers and max-sim-steps must be positive")
        if args.first_seed < 0 or args.first_seed + args.episodes > 2**32:
            parser.error("seeds must be unsigned 32-bit integers")
        cases = [
            [task, condition]
            for task in dict.fromkeys(args.tasks)
            for condition in TASKS[task].conditions
            if args.conditions is None or condition in args.conditions
        ]
        if not cases:
            parser.error("no supported task and condition combinations selected")
        settings = dict(cases=cases, first_seed=args.first_seed, episodes=args.episodes,
                        max_sim_steps=args.max_sim_steps, reviewer=args.reviewer, model=MODEL, effort=EFFORT)
        if args.stage == "tool_call":
            from .rollout import R1Client
            from .acg_tool import NATIVE_STRATEGY
            from .robofactory.tool_schema import STRATEGY
            settings.update(stage=args.stage, tool_strategy=STRATEGY,
                            checkpoint=R1Client(f"http://127.0.0.1:{args.port}").health_check()["checkpoint"])
            if args.scheduler == "acg":
                settings.update(scheduler="acg", tool_strategy=NATIVE_STRATEGY)
    seeds = range(settings["first_seed"], settings["first_seed"] + settings["episodes"])
    groups = [(task, condition, root / task / condition) for task, condition in settings["cases"]]
    if not args.report_only:
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".running").open("x"):
            pass
        try:
            if manifest.exists():
                if json.loads(manifest.read_text(encoding="utf8")) != settings:
                    parser.error("existing batch settings differ; use the original settings or a new output directory")
            else:
                write_json(manifest, settings)
            episodes = [(task, condition, seed, folder / str(seed))
                        for task, condition, folder in groups for seed in seeds]
            asyncio.run(run_batch(episodes, settings, args.workers, args.port, args.gpus))
        finally:
            (root / ".running").unlink()
    report(groups, seeds, settings.get("stage", "generate"))


if __name__ == "__main__":
    main()
