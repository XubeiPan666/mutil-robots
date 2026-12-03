"""Local R1 inference endpoint for the coordination experiment."""

import argparse
import base64
import dataclasses
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from . import R1_CONFIG

CAMERAS = ("image_agent0", "image_agent1", "global_image")


def create_app(policy, checkpoint):
    from flask import Flask, jsonify, request

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

    @app.get("/health")
    def health():
        return jsonify(status="healthy", model_loaded=True, config=R1_CONFIG, checkpoint=str(checkpoint))

    @app.post("/r1/propose")
    def propose():
        example = request.get_json()
        try:
            seed, decision = example.pop("noise_key")
            if any(type(v) is not int or not 0 <= v < 2**32 for v in (seed, decision)):
                raise ValueError("Invalid episode seed or proposal index")
            for key in CAMERAS:
                with Image.open(BytesIO(base64.b64decode(example[key], validate=True))) as img:
                    if img.format != "PNG" or max(img.size) > 2048:
                        raise ValueError("Expected RGB camera PNG at most 2048 pixels per side")
                    example[key] = np.array(img.convert("RGB"))
            for i in range(2):
                key = f"joint_position_agent{i}"
                example[key] = np.asarray(example[key], dtype=np.float32)
                grip = float(example[f"gripper_position_agent{i}"])
                if example[key].shape != (7,) or not np.isfinite(example[key]).all() or not np.isfinite(grip):
                    raise ValueError("Invalid arm state")
                example[f"gripper_position_agent{i}"] = grip
            example["prompt"] = example["task"]
            instructions = example["prompt"].split("|")
            if len(instructions) != 2 or not all(s.strip() for s in instructions):
                raise ValueError("Expected two arm instructions")
        except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
            return jsonify(error=str(exc)), 400
        noise = np.random.default_rng([seed, decision]).standard_normal((50, 64), dtype=np.float32)
        actions = np.asarray(policy.infer(example, noise=noise)["actions"])
        if actions.shape != (50, 16) or not np.isfinite(actions).all():
            raise RuntimeError("R1 output must be a finite, absolute (50, 16) array")
        return jsonify(actions=actions.tolist())

    return app


def deployment_config(checkpoint):
    """Build the R1 inference transforms using only the stats shipped in this checkpoint."""
    from openpi.training.config import AssetsConfig, SimpleDataConfig, get_config

    files = sorted((checkpoint / "assets").glob("*/norm_stats.json"))
    if len(files) != 1 or not (checkpoint / "params").is_dir():
        raise ValueError("Expected one stats asset and JAX params in the R1 checkpoint")
    stats = json.loads(files[0].read_text(encoding="utf8"))["norm_stats"]
    for group in ("actions", "state"):
        for key in ("mean", "std", "q01", "q99"):
            values = np.asarray(stats[group][key], dtype=float)
            if values.shape != (32,) or not np.isfinite(values).all() or np.any(values[8:] != 0):
                raise ValueError("Expected shared single-arm (8 active + 24 padding) normalization")
    config = get_config(R1_CONFIG)
    data = config.data
    inference = SimpleDataConfig(
        repo_id=data.repo_id,
        base_config=data.base_config,
        assets=AssetsConfig(assets_dir=str(checkpoint / "assets"), asset_id=files[0].parent.name),
        data_transforms=data.data_transforms,
        model_transforms=data.model_transforms,
    )
    return dataclasses.replace(config, data=inference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--port", type=int, default=20011)
    parser.add_argument("--port-file", type=Path, help="Publish the bound port for a local rollout")
    args = parser.parse_args()
    from openpi.policies.policy_config import create_trained_policy

    path = args.checkpoint_dir.resolve(strict=True)
    policy = create_trained_policy(deployment_config(path), path)
    app = create_app(policy, path)
    if args.port_file is None:
        app.run(host="127.0.0.1", port=args.port, threaded=False)
        return
    serve_with_port_file(app, args.port, args.port_file)


def serve_with_port_file(app, port, port_file):
    from werkzeug.serving import make_server

    with make_server("127.0.0.1", port, app) as server:
        temporary = port_file.with_suffix(".tmp")
        temporary.write_text(f"{server.server_port}\n", encoding="ascii")
        temporary.replace(port_file)
        server.serve_forever()


if __name__ == "__main__":
    main()
