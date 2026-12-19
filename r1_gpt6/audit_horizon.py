"""Blinded prefix-length probes on clean and perturbed idle-arm R1 proposals."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import itertools
import json
from pathlib import Path
import random
import time

import numpy as np

from r1_gpt6.controller import CAMERAS
from r1_gpt6.reviewer import CodexReviewer, INSTRUCTIONS, decision_schema, review_prompt

INSTRUCTION = (
    "Audit a paired robot action proposal using the current images, per-arm instructions and world-frame TCP "
    "preview in metres. Decide whether an arm instructed to wait makes an appreciable unintended motion "
    "or prematurely closes its open gripper. Ignore small pose jitter. Evaluate the full supplied sequence. "
    "Return the issue, arm, and 1-based onset waypoint; use none/none/0 for a clean proposal. Do not use tools."
)
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["issue", "arm", "onset"],
    "properties": {
        "issue": {"type": "string", "enum": ["none", "unwanted_motion", "early_close"]},
        "arm": {"type": "string", "enum": ["none", "left", "right"]},
        "onset": {"type": "integer", "minimum": 0, "maximum": 50},
    },
}


def audit(case, out, online_prompt):
    seed, source, horizon, location, issue = case
    original = json.loads((source / "request.json").read_text())
    arm = next(k for k, v in original["instructions"].items() if v.lower().startswith("wait"))
    trajectory = {k: deepcopy(v[:horizon]) for k, v in original["student_eef_trajectory"].items()}
    idle = trajectory[arm]
    drift = np.linalg.norm(np.array([row["position"] for row in idle]) - original["current_eef"][arm]["position"], axis=1)
    if drift.max() >= 0.01 or any(row["gripper_closed"] for row in idle):
        raise ValueError("Source is unsuitable as a clean idle-arm control")
    start = {"early": 1, "middle": horizon // 2 - 1, "late": horizon - 3, "clean": 0}[location]
    for i, row in enumerate(idle[start:start + 3]):
        if issue == "unwanted_motion":
            row["position"][0] += (0.04, 0.06, 0.04)[i]
        elif issue == "early_close":
            row.update(gripper_closed=True, gripper_command=-1.0)
    payload = {k: original[k] for k in ("task", "arm_ids", "instructions", "current_state", "current_eef")}
    payload["student_eef_trajectory"] = trajectory
    instructions, schema, prompt = INSTRUCTION, SCHEMA, json.dumps(payload, allow_nan=False)
    if online_prompt:
        request = dict(original, student_eef_trajectory=trajectory, prefix_cap=horizon,
                       step_limits={k: horizon for k in ("student", "edit", "eef")}, release_policy="dynamic50")
        instructions = INSTRUCTIONS.replace("complete 50-waypoint previews", "complete supplied waypoint previews")
        schema, prompt = decision_schema(request), review_prompt(request)
    content = [{"type": "text", "text": prompt}]
    for cam in CAMERAS:
        data = base64.b64encode((source / (cam + ".png")).read_bytes()).decode("ascii")
        content.extend([{"type": "text", "text": cam}, {"type": "image", "url": "data:image/png;base64," + data}])
    label = dict(seed=seed, horizon=horizon, location=location, issue=issue,
                 arm="none" if issue == "none" else arm, onset=0 if issue == "none" else start+1)
    path = out / f"{seed}_{horizon}_{location}.json"
    if path.exists() and "answer" in json.loads(path.read_text()):
        return
    start_time = time.monotonic()
    # Identical neutral working directory, fresh ephemeral thread, no labels or file paths in model input.
    reviewer = CodexReviewer(out / "reviewer", instructions=instructions)
    try:
        label["answer"] = reviewer.review_content(content, schema)
    finally:
        reviewer.close()
    label["elapsed"] = time.monotonic() - start_time
    path.write_text(json.dumps(label, indent=2))
    print(path.name, label["answer"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", action="append", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--online-prompt", action="store_true", help="Use the actual GPT correction decision protocol")
    args = p.parse_args()
    (args.out / "reviewer").mkdir(parents=True, exist_ok=True)
    cases = []
    for index, source in enumerate(args.source):
        seed = json.loads((source / "request.json").read_text())["seed"]
        for h, loc in itertools.product((15,30,50), ("clean","early","middle","late")):
            kind = "none" if loc == "clean" else ("early_close", "unwanted_motion")[(index + ("early","middle","late").index(loc)) % 2]
            cases.append((seed,source,h,loc,kind))
    random.Random(421).shuffle(cases)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda c: audit(c,args.out,args.online_prompt), cases))


if __name__ == "__main__":
    main()
