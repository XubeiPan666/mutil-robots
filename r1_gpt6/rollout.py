"""Run one clean stack-cubes episode with R1 and an optional GPT-6 reviewer."""

import argparse
import base64
import os
from pathlib import Path
import sys

import numpy as np
import requests

from .action_capacity import GENERATE, GenerationController
from . import R1_CONFIG
from .controller import CAMERAS, Coordinator, write_json
from .reviewer import ApiReviewer, CodexReviewer, MODEL, EFFORT, png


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
    parser.add_argument("--stage", required=True, choices=["baseline", "observe", "prefix", "correct", "schedule", "continue10", "generate", "initial10"])
    parser.add_argument("--record-baseline", action="store_true", help="Save R1 candidates and execution records")
    parser.add_argument("--condition", default="indomain", choices=["indomain", "reorder", "sync", "syncreorder"])
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--prefix", type=int, choices=range(1, 6), default=5, help="Fixed length for the pure R1 prefix stage")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this episode")
    parser.add_argument("--port", type=int, default=20011)
    parser.add_argument("--reviewer", choices=["codex", "api"], default="codex",
                        help="GPT stages only: ChatGPT login (default) or OpenAI Responses API via OPENAI_API_KEY")
    parser.add_argument("--max-sim-steps", type=int, default=4000)
    parser.add_argument("--max-waypoints", type=int, help="Optional tighter policy waypoint budget")
    parser.add_argument("--release-policy", choices=["dynamic15", "dynamic50", "fixed50", "matched50", "legacy"])
    parser.add_argument("--plan-length", type=int, choices=[10, 25, 50, 100], default=50)
    parser.add_argument("--execute-length", type=int)
    parser.add_argument("--edit-limit", type=int, choices=[10, 25, 50])
    args = parser.parse_args()
    execute_length = args.plan_length if args.execute_length is None else args.execute_length
    if not 1 <= execute_length <= args.plan_length:
        parser.error("execute-length must be between 1 and plan-length")
    if (args.plan_length, execute_length) != (50, 50) and args.stage != "generate":
        parser.error("variable plan and execution lengths require generate")
    if args.edit_limit is not None and (args.stage, args.release_policy) != ("correct", "matched50"):
        parser.error("edit-limit requires correct and matched50")
    if args.release_policy is not None and args.stage != "correct":
        parser.error("--release-policy requires --stage correct")
    release_policy = (args.release_policy or "dynamic50") if args.stage == "correct" else None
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
    client = R1Client(f"http://127.0.0.1:{args.port}", args.seed)
    reviewer = None
    try:
        generates = args.stage in ("continue10", "generate", "initial10")
        health = None if args.stage == "generate" else client.health_check()
        os.environ["VLA_SERVER_URL"] = client.url
        sys.path.insert(0, str(factory / "script/MACG/two_arms_stack_cube"))
        sys.path.insert(0, str(factory))
        os.chdir(factory)
        import eval_two_arms_stackcube as evaluator

        evaluator.client = client
        uses_gpt = generates or args.stage in ("observe", "correct", "schedule")
        write_json(
            out / "run.json",
            dict(
                stage=args.stage,
                release_policy=release_policy,
                plan_length=args.plan_length, execute_length=execute_length, edit_limit=args.edit_limit,
                seed=args.seed,
                condition=args.condition,
                policy=health,
                reviewer=MODEL if uses_gpt else None,
                reviewer_backend=args.reviewer if uses_gpt else None,
                effort=EFFORT if uses_gpt else None,
                prefix=args.prefix if args.stage == "prefix" else None,
                max_sim_steps=args.max_sim_steps,
                max_waypoints=args.max_waypoints,
            ),
        )
        if uses_gpt:
            if args.reviewer == "api":
                if generates:
                    raise ValueError("Paired generation uses the Codex reviewer")
                reviewer = ApiReviewer()
            else:
                agent_dir = out / "reviewer"
                agent_dir.mkdir()
                reviewer = CodexReviewer(agent_dir, timeout=max(600, 12 * args.plan_length), instructions=GENERATE) if generates else CodexReviewer(agent_dir)
        controller = GenerationController if generates else Coordinator
        hybrid = controller(args.stage, reviewer, out, args.prefix, args.condition, args.seed,
                             release_policy=None if release_policy == "legacy" else release_policy)
        if generates:
            hybrid.plan_length = args.plan_length
            hybrid.execute_length = execute_length
        hybrid.edit_limit = args.edit_limit
        hybrid.record_baseline = args.record_baseline and args.stage == "baseline"
        reversed_order = args.condition in ("reorder", "syncreorder")
        config = evaluator.Args(
            seed=args.seed,
            status="two_arms_stack_cube_" + ("21" if reversed_order else "12"),
            phase_config=f"script/MACG/two_arms_stack_cube/stack_cubes_{args.condition}.yaml",
            sim_backend="cpu",
            record_dir=str(out / "video"),
            quiet=True,
            max_steps=args.max_waypoints,
            timeout_s=float("inf"),
        )
        metrics = evaluator.main(config, hybrid=hybrid, waypoint_budget=args.max_waypoints, max_sim_steps=args.max_sim_steps)
        metrics["r1_predictions"] = client.index
        write_json(out / "metrics.json", metrics)
    except Exception as exc:
        write_json(out / "error.json", dict(type=type(exc).__name__, detail=str(exc)))
        raise
    finally:
        if reviewer is not None:
            reviewer.close()
        client.session.close()


if __name__ == "__main__":
    main()
