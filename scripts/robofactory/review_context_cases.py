"""Print the matched J1/J2 case list or the two batch commands, without launching anything."""

import argparse
from pathlib import Path
import shlex


TASKS = ("LiftBarrier", "CameraAlignment", "TakePhoto")


def cases(count):
    return [f"{task}:{seed}" for seed in range(1000, 1000 + count) for task in TASKS]


def command(root, mode, port, devices, count):
    args = ["python", "-m", "r1_gpt6.robofactory.batch", str(root), "--r1-controller", "tool_call",
            "--sd", "on", "--jar", "on", "--review-context", mode, "--r1-port", str(port),
            "--r1-prefix", "50", "--acg-wrist", "--max-sim-steps", "4000",
            "--workers-per-gpu", "1", "--gpus", *devices]
    for case in cases(count):
        args.extend(["--case", case])
    return args


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--gpus", nargs="+", required=True)
    parser.add_argument("--count", type=int, choices=(5, 20), default=5)
    opts = parser.parse_args()
    for context in ("independent", "joint_context"):
        print(shlex.join(command(opts.root, context, opts.port, opts.gpus, opts.count)))
