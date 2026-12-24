"""Run one clean ACG-Bench episode with R1, an optional GPT reviewer, or GPT alone."""

import argparse
import base64
from importlib import import_module
from tempfile import TemporaryDirectory
import os
import shutil
from pathlib import Path
import sys

import numpy as np
import requests

from . import R1_CONFIG
from .controller import CAMERAS, PLANNING_STAGES, Coordinator, write_json
from .generate import GENERATION_INSTRUCTIONS, GENERATION_TIMEOUT, GenerationController, MAX_WAYPOINTS_PER_TURN
from .reviewer import ApiReviewer, CodexReviewer, INSTRUCTIONS, MODEL, EFFORT, png
from .tasks import TASKS


class R1Client:
    def __init__(self, url, seed=1000):
        self.seed = seed
        self.index = 0
        self.url = url.rstrip("/")
        self.session = requests.Session()
        self.session.trust_env = False

    def health_check(self):
        response = self.session.get(self.url + "/health", timeout=10)
        response.raise_for_status()
        health = response.json()
        if health.get("config") != R1_CONFIG or not health.get("model_loaded") or not health.get("checkpoint"):
            raise RuntimeError("Start the R1 research server with python -m r1_gpt6.serve")
        return health

    def infer(self, example):
        data = dict(example, noise_key=[self.seed, self.index])
        for key in CAMERAS:
            data[key] = base64.b64encode(png(data[key])).decode("ascii")
        for i in range(2):
            key = f"joint_position_agent{i}"
            data[key] = np.asarray(data[key]).tolist()
        response = self.session.post(self.url + "/r1/propose", json=data, timeout=(10, 300))
        response.raise_for_status()
        self.index += 1
        return response.json()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True,
                        choices=["baseline", "observe", "prefix", "correct", *PLANNING_STAGES, "schedule", "generate", "tool_call"])
    parser.add_argument("--task", choices=TASKS, default="stack_cubes")
    parser.add_argument("--condition", default="indomain", choices=["indomain", "reorder", "sync", "syncreorder"])
    parser.add_argument("--release-policy", choices=["matched50"],
                        help="Release the full chunk, with prefix edits only in correction modes")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--prefix", type=int, choices=range(1, 6), default=5, help="Fixed length for the pure R1 prefix stage")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this episode")
    parser.add_argument("--scheduler", choices=["gpt", "acg"], default="gpt",
                        help="Source of current R1 instructions in tool_call")
    parser.add_argument("--port", type=int, default=20011)
    parser.add_argument("--reviewer", choices=["codex", "api"], default="codex",
                        help="GPT stages only: ChatGPT login (default) or OpenAI Responses API via OPENAI_API_KEY")
    parser.add_argument("--max-sim-steps", type=int, default=4000)
    parser.add_argument("--max-waypoints", type=int, help="Optional tighter policy waypoint budget")
    args = parser.parse_args()
    if args.scheduler == "acg" and args.stage != "tool_call":
        parser.error("--scheduler acg requires --stage tool_call")
    tool = args.stage == "tool_call"
    if tool and (args.reviewer != "codex" or args.max_waypoints is not None):
        parser.error("tool_call uses Codex and --max-sim-steps only")
    if args.release_policy and args.stage not in ("correct", *PLANNING_STAGES):
        parser.error("--release-policy requires correct, plan_correct or plan_only")
    if args.stage in PLANNING_STAGES and args.task != "place_object_bowl_cabinet":
        parser.error(f"{args.stage} currently supports place_object_bowl_cabinet only")
    if args.stage == "plan_only":
        args.release_policy = "matched50"
    task = TASKS[args.task]
    if args.condition not in task.conditions:
        parser.error(f"{args.task} supports conditions: {task.conditions}")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be an unsigned 32-bit integer")
    if args.max_sim_steps < 1:
        parser.error("--max-sim-steps must be positive")
    if args.max_waypoints is None:
        args.max_waypoints = args.max_sim_steps
    if args.max_waypoints < 1:
        parser.error("--max-waypoints must be positive")
    factory = Path(__file__).resolve().parents[1] / "third_party/future-robots-eval/RoboFactory"
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    generates = args.stage == "generate"
    client = None if generates else R1Client(f"http://127.0.0.1:{args.port}", args.seed)
    reviewer = None
    reviewer_workspace = None
    try:
        health = client.health_check() if client is not None else None
        task_dir = f"script/MACG/{task.scene}"
        sys.path.insert(0, str(factory / task_dir))
        sys.path.insert(0, str(factory))
        os.chdir(factory)
        evaluator = import_module(task.evaluator)

        evaluator.client = client
        uses_gpt = tool or generates or args.stage in ("observe", "correct", *PLANNING_STAGES, "schedule")
        write_json(
            out / "run.json",
            dict(
                stage=args.stage,
                scheduler=args.scheduler if tool else None,
                release_policy=args.release_policy,
                task=args.task,
                seed=args.seed,
                condition=args.condition,
                policy=health,
                reviewer=MODEL if uses_gpt else None,
                reviewer_backend=args.reviewer if uses_gpt else None,
                effort=EFFORT if uses_gpt else None,
                prefix=args.prefix if args.stage == "prefix" else None,
                max_sim_steps=args.max_sim_steps,
                max_waypoints=args.max_waypoints,
                max_generated_waypoints=MAX_WAYPOINTS_PER_TURN if generates or tool else None,
            ),
        )
        if uses_gpt:
            instructions = GENERATION_INSTRUCTIONS if generates else INSTRUCTIONS
            if args.stage == "plan_only":
                instructions = (
                    "On PLAN choose the two R1 instructions from the supplied vocabulary based on observations. "
                    "Respond only with the plan schema. Compare previous and current RGB images, robot state "
                    "and executed commands. Negative gripper commands close, positive open. Do not use tools."
                )
            elif args.stage == "plan_correct":
                instructions = (
                    "Alternate PLAN and REVIEW calls. On PLAN choose the two R1 instructions from "
                    "the supplied vocabulary based on observations. Respond only with the plan schema. "
                    "The following action review rules apply only on REVIEW calls.\n" + INSTRUCTIONS
                )
            timeout = GENERATION_TIMEOUT if generates else 300
            if tool:
                from .acg_tool import ACGTool, PHASE_INSTRUCTIONS, TOOL_INSTRUCTIONS
                from .robofactory.rollout import Meter
                reviewer_workspace = TemporaryDirectory(prefix="acg-tool-")
                instructions = PHASE_INSTRUCTIONS if args.scheduler == "acg" else TOOL_INSTRUCTIONS
                reviewer = CodexReviewer(reviewer_workspace.name, 600, factory=Meter, instructions=instructions)
            elif args.reviewer == "api":
                reviewer = ApiReviewer(timeout=timeout, instructions=instructions)
            else:
                reviewer_workspace = TemporaryDirectory(prefix="r1-review-")
                reviewer = CodexReviewer(reviewer_workspace.name, timeout=timeout, instructions=instructions)
        if tool:
            hybrid = ACGTool(args.task, args.condition, reviewer, client, health["checkpoint"], out, scheduler=args.scheduler)
        else:
            coordinator = GenerationController if generates else Coordinator
            hybrid = coordinator(args.stage, reviewer, out, args.prefix, args.condition, args.seed,
                                 release_policy=args.release_policy)
            hybrid.task = args.task
        config = evaluator.Args(
            seed=args.seed,
            status=task.status(args.condition),
            phase_config=f"{task_dir}/{args.task}_{args.condition}.yaml",
            sim_backend="cpu",
            record_dir=str(out / "video"),
            quiet=True,
            max_steps=args.max_waypoints,
            timeout_s=float("inf"),
        )
        metrics = evaluator.main(config, hybrid=hybrid, waypoint_budget=args.max_waypoints, max_sim_steps=args.max_sim_steps)
        metrics_pending = out / "metrics.json.tmp"
        write_json(metrics_pending, metrics)
        metrics_pending.replace(out / "metrics.json")
    except Exception as exc:
        write_json(out / "error.json", dict(type=type(exc).__name__, detail=str(exc)))
        raise
    finally:
        if reviewer is not None:
            reviewer.close()
        if reviewer_workspace is not None:
            stderr_log = Path(reviewer_workspace.name) / "stderr.log"
            if stderr_log.is_file():
                shutil.copyfile(stderr_log, out / "reviewer.stderr.log")
            reviewer_workspace.cleanup()
        if client is not None:
            client.session.close()


if __name__ == "__main__":
    main()
