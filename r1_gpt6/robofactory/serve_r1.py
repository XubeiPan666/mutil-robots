"""Local-only single-arm R1 inference in the OpenPI environment."""
import argparse
import io
import os
from pathlib import Path

import numpy as np

from .tasks import TASKS

V2 = "pi05_robofactory_r1_atomic_v2"
TASK_V2 = "pi05_robofactory_r1_task_v2"
SKILL_V3 = "pi05_robofactory_r1_skill_lora_atomic_v3"
CONFIG = os.environ.get("RF_R1_CONFIG", V2)
if CONFIG not in (V2, TASK_V2, SKILL_V3):
    raise ValueError(f"Unsupported RoboFactory R1 config: {CONFIG}")


def validate_task_prompts(task, n, prompts):
    count, goal = TASKS[task]
    if count != n or not prompts or prompts != [goal] * len(prompts):
        raise ValueError("Expected the training task goal for each delegated arm")


def predict(policy, states, cameras, prompts, seed, decision, arm_indices=None):
    n = len(states)
    indices = list(range(n)) if arm_indices is None else arm_indices
    if (not 1 <= n <= 4 or states.shape != (n, 8) or not np.isfinite(states).all()
            or not isinstance(indices, list) or not indices or any(type(i) is not int or not 0 <= i < n for i in indices)
            or len(set(indices)) != len(indices) or len(prompts) != len(indices)
            or cameras.shape != (1 if n == 1 else n + 1, 240, 320, 3)
            or cameras.dtype != np.uint8):
        raise ValueError("Unexpected observation layout")
    actions = []
    # Keep physical arm IDs for views and noise even for a singleton subset.
    for i, prompt in zip(indices, prompts):
        example = dict(state=states[i], prompt=str(prompt),
                       image={"base_0_rgb": cameras[0],
                              "left_wrist_0_rgb": cameras[i+1] if n > 1 else np.zeros_like(cameras[0])},
                       image_mask={"base_0_rgb": True, "left_wrist_0_rgb": n > 1})
        noise = np.random.default_rng([seed, decision, i]).standard_normal((50, 32), dtype=np.float32)
        actions.append(policy.infer(example, noise=noise)["actions"])
    # The trained policy output transform has already restored absolute joint targets.
    result = np.stack(actions, axis=1)
    if result.shape != (50, len(indices), 8) or not np.isfinite(result).all():
        raise ValueError("Invalid R1 prediction")
    return result


def main():
    from flask import Flask, jsonify, request
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config
    from ..serve import serve_with_port_file

    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("port_file", type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    family = checkpoint.parent.parent.name
    if (CONFIG == TASK_V2 or family in (V2, TASK_V2, SKILL_V3)) and family != CONFIG:
        parser.error("RF_R1_CONFIG does not match the checkpoint")
    policy = create_trained_policy(get_config(CONFIG), checkpoint)
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 2000000

    @app.post("/infer")
    def infer():
        with np.load(io.BytesIO(request.data), allow_pickle=False) as data:
            indices = data["arm_indices"].tolist() if "arm_indices" in data else None
            prompts = data["prompts"].tolist()
            if CONFIG == TASK_V2:
                validate_task_prompts(data["task"].item(), len(data["states"]), prompts)
            elif "task" in data:
                raise ValueError("Task-level request reached the wrong expert")
            actions = predict(policy, data["states"], data["cameras"], prompts,
                              int(data["seed"]), int(data["decision"]), indices)
        extra = dict(expert_prompts=prompts) if CONFIG == TASK_V2 else {}
        return jsonify(actions=actions.tolist(), checkpoint=str(checkpoint), config=CONFIG, arm_indices=indices, **extra)

    serve_with_port_file(app, 0, args.port_file)


if __name__ == "__main__":
    main()
