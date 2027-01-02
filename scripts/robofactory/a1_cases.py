"""Build the 80-case Table 5 A1 batch. By default only print the manifest."""
import argparse
import json
import os
from pathlib import Path

from r1_gpt6.robofactory.tasks import TASKS


TASK_NAMES = ("LiftBarrier", "TwoRobotsStackCube", "PlaceFood", "PassShoe",
              "CameraAlignment", "ThreeRobotsStackCube", "TakePhoto", "LongPipelineDelivery")
CONFIG = "pi05_robofactory_r1_task_v2"


def manifest(checkpoint, gpus):
    cases = [(task, seed) for seed in range(1000, 1010) for task in TASK_NAMES]
    if len(gpus) != 2 or len(set(gpus)) != 2 or not all(g.startswith("GPU-") for g in gpus):
        raise ValueError("Expected two separate simulator GPU UUIDs")
    if checkpoint.parent.parent.name != CONFIG or checkpoint.name != "29999":
        raise ValueError("Expected the final task-level checkpoint")
    return dict(policy=CONFIG, checkpoint=str(checkpoint), model="gpt-6.2-sol", effort="high",
                account="suger", speed="standard", controller="tool_call", prefix=50, release="adaptive",
                max_sim_steps=4000, wrist="acg_tcp", resolution="320x240", gpus=gpus, workers_per_gpu=3,
                goals={k: TASKS[k][1] for k in TASK_NAMES}, cases=cases)


def command(plan, root, port):
    args = ["python", "-u", "-m", "r1_gpt6.robofactory.batch", str(root),
            "--r1-controller", plan["controller"], "--r1-port", str(port), "--acg-wrist",
            "--r1-prefix", str(plan["prefix"]), "--max-sim-steps", str(plan["max_sim_steps"]),
            "--workers-per-gpu", str(plan["workers_per_gpu"]), "--gpus", *plan["gpus"]]
    for task, seed in plan["cases"]:
        args.extend(["--case", f"{task}:{seed}"])
    return args


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gpus", nargs=2, required=True)
    parser.add_argument("--run-port", type=int, help="Explicitly launch using an already running A1 service")
    args = parser.parse_args()
    plan = manifest(args.checkpoint.resolve(strict=True), args.gpus)
    serialized = json.dumps(plan, indent=2) + "\n"
    if args.run_port is None:
        print(serialized, end="")
    else:
        if not 1 <= args.run_port <= 65535:
            parser.error("Invalid port")
        if (not os.getenv("RF_ACCOUNT_DIGEST") or os.getenv("CODEX_HOME") != "/data6/pxb/codex-homes/suger"
                or os.getenv("OPENAI_API_KEY") or os.getenv("CODEX_API_KEY")):
            parser.error("Missing pinned suger environment")
        destination = args.root.resolve()
        if destination.exists():
            if (destination / "manifest.json").read_text() != serialized:
                parser.error("Refusing to mix experiments")
        else:
            destination.mkdir(parents=True)
            (destination / "manifest.json").write_text(serialized)
        os.environ.update(RF_R1_CONFIG=CONFIG, RF_A1_CHECKPOINT=plan["checkpoint"],
                          R1_GPT_MODEL=plan["model"], R1_GPT_EFFORT=plan["effort"])
        cmd = command(plan, destination, args.run_port)
        os.execvp(cmd[0], cmd)
