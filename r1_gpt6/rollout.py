"""Run one clean stack-cubes episode with R1 and an optional GPT-6 reviewer."""

import argparse
import base64
import os
from pathlib import Path
import sys

import numpy as np
import requests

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
    parser.add_argument("--stage", required=True, choices=["baseline", "observe", "prefix", "correct", "schedule"])
    parser.add_argument("--condition", default="indomain", choices=["indomain", "reorder", "sync", "syncreorder"])
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--prefix", type=int, choices=range(1, 6), default=5, help="Fixed length for the pure R1 prefix stage")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this episode")
    parser.add_argument("--port", type=int, default=20011)
    parser.add_argument("--reviewer", choices=["codex", "api"], default="codex",
                        help="GPT stages only: ChatGPT login (default) or OpenAI Responses API via OPENAI_API_KEY")
    parser.add_argument("--max-sim-steps", type=int, default=4000)
    parser.add_argument("--max-waypoints", type=int, help="Optional tighter policy waypoint budget")
    args = parser.parse_args()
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
        health = client.health_check()
        os.environ["VLA_SERVER_URL"] = client.url
        sys.path.insert(0, str(factory / "script/MACG/two_arms_stack_cube"))
        sys.path.insert(0, str(factory))
        os.chdir(factory)
        import eval_two_arms_stackcube as evaluator

        evaluator.client = client
        uses_gpt = args.stage in ("observe", "correct", "schedule")
        write_json(
            out / "run.json",
            dict(
                stage=args.stage,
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
                reviewer = ApiReviewer()
            else:
                agent_dir = out / "reviewer"
                agent_dir.mkdir()
                reviewer = CodexReviewer(agent_dir)
        hybrid = Coordinator(args.stage, reviewer, out, args.prefix, args.condition, args.seed)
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
