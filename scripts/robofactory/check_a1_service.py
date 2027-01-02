"""Read-only A1 inference check using training observations, without a simulator or GPT."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import requests

from openpi.training.robofactory_dataset import AtomicArmDataset
from r1_gpt6.robofactory import r1, serve_r1
from scripts.robofactory.a1_cases import TASK_NAMES


def check(source, labels, port):
    if serve_r1.CONFIG != serve_r1.TASK_V2 or not os.environ.get("RF_A1_CHECKPOINT"):
        raise RuntimeError("Pin A1 config and checkpoint before testing")
    dataset = AtomicArmDataset(source, labels, 50)
    examples = {}
    for end, row in zip(dataset.ends, dataset.rows):
        task = row["task"]
        n, goal = r1.TASKS[task]
        if len(row["arm_ids"]) != n or any(x["instructions"] != [goal] * n for x in row["intervals"]):
            raise ValueError(f"Training labels disagree with the inference goal for {task}")
        examples.setdefault(task, end - row["action_steps"] * n)

    with requests.Session() as session:
        session.trust_env = False
        for task in TASK_NAMES:
            n, goal = r1.TASKS[task]
            samples = [dataset[examples[task]+i] for i in range(n)]
            states = np.stack([x["state"] for x in samples])
            cameras = np.stack([samples[0]["image"]["base_0_rgb"]] +
                               [x["image"]["left_wrist_0_rgb"] for x in samples])
            args = SimpleNamespace(task=task, seed=1000, r1_port=port)
            actions, _ = r1.infer(session, args, states, cameras, [goal]*n, 0, arm_indices=list(range(n)))
            if task == "TakePhoto":
                subset, _ = r1.infer(session, args, states, cameras, [goal]*2, 0, arm_indices=[1, 3])
                np.testing.assert_allclose(subset, actions[:, [1, 3]], rtol=1e-4, atol=1e-5)
            print(json.dumps(dict(task=task, actions=actions.shape, goal=goal)), flush=True)
    print(f"Verified {len(dataset.rows)} demonstrations and {len(dataset)} indexed samples' labels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("port", type=int)
    cli = parser.parse_args()
    check(cli.source, cli.labels, cli.port)
