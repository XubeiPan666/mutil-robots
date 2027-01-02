"""Single seed rollout. Run from the original upstream RoboFactory checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from ..controller import write_json
from ..kinematics import RobotArm, pose
from ..reviewer import CodexReviewer, EFFORT, MODEL, png
from ..upstream.transport import StdioAppServer
from .generate import PROMPT, interpolate, schema, validate
from .tasks import TASKS
from .phases import CONTROLLERS
from .serve_r1 import CONFIG as R1_CONFIG, TASK_V2
from . import risk, semantic, temporal
from .uncertainty import CONTEXT, GATED, HYBRIDS, JOINT
from .wrist_camera import WRIST_PROMPT, camera_names, sensor_variant

RESOLUTIONS = ("320x240", "640x480", "1280x720", "1920x1080")


def add_gpt_options(parser):
    cams = parser.add_mutually_exclusive_group()
    cams.add_argument("--wrist-camera", action="store_true", help="Original 90 degree hand camera")
    cams.add_argument("--acg-wrist", action="store_true", help="ACG 120 degree TCP camera on every arm")
    parser.add_argument("--max-sim-steps", type=int, help="Override the task limit in env.step calls")


def check_gpt_options(parser, args):
    if R1_CONFIG == TASK_V2 and (args.r1_controller != "tool_call" or not args.acg_wrist
                                or args.max_sim_steps != 4000 or (MODEL, EFFORT) != ("gpt-6.2-sol", "high")
                                or not os.getenv("RF_A1_CHECKPOINT")):
        parser.error("A1 requires tool_call, ACG wrist views, 4000 steps, Sol High and a pinned checkpoint")
    if args.max_sim_steps is not None and args.max_sim_steps < 1:
        parser.error("--max-sim-steps must be positive")
    if args.r1_port is not None:
        if args.wrist_camera:
            parser.error("The original hand camera is for pure GPT only")
        if args.r1_controller not in HYBRIDS and (args.acg_wrist or args.max_sim_steps is not None):
            parser.error("Use a GPT controller for ACG wrist views and custom time limits")


def episode_limit(env, task, requested):
    if requested is None:
        from mani_skill.utils.registration import REGISTERED_ENVS
        return REGISTERED_ENVS[task + "-rf"].max_episode_steps

    # ManiSkill's time limit wrapper overrides the registered default at gym.make().
    wrapper = env
    limits = []
    while wrapper is not env.unwrapped:
        if "_max_episode_steps" in vars(wrapper):
            limits.append(wrapper._max_episode_steps)
        wrapper = wrapper.env
    if not limits or any(x != requested for x in limits):
        raise RuntimeError(f"Expected {requested} control steps, environment limits are {limits}")
    return requested


def sensor_size(resolution):
    width, height = map(int, resolution.split("x"))
    return dict(width=width, height=height)


class Meter(StdioAppServer):
    total = None
    limits = None

    def next_message(self, timeout):
        msg = super().next_message(timeout)
        params = msg.get("params", {})
        if msg.get("method") == "thread/tokenUsage/updated":
            self.total = params["tokenUsage"]["total"]
        if msg.get("method") == "account/rateLimits/updated":
            self.limits = params["rateLimits"]
        return msg


class A1Meter(Meter):
    """Pin the subscription and verify the standard tier before any model turn."""

    def __init__(self, argv, workspace):
        if (os.getenv("CODEX_HOME") != "/data6/pxb/codex-homes/suger" or not os.getenv("RF_ACCOUNT_DIGEST")
                or os.getenv("OPENAI_API_KEY") or os.getenv("CODEX_API_KEY")):
            raise RuntimeError("A1 requires the pinned suger subscription")
        super().__init__(["/data6/pxb/codex-homes/bin/codex-suger", "-c", "features.fast_mode=false",
                          *argv[1:]], workspace)

    def request(self, method, params, timeout):
        result = super().request(method, params, timeout)
        if method == "account/read":
            account = result.get("account") or {}
            email = (account.get("email") or "").strip().lower()
            if (account.get("type") != "chatgpt" or not email
                    or hashlib.sha256(email.encode()).hexdigest() != os.environ["RF_ACCOUNT_DIGEST"]):
                raise RuntimeError("Unexpected A1 account")
            config = super().request("config/read", {"includeLayers": False}, timeout)["config"]
            if (config.get("features", {}).get("fast_mode") is not False
                    or config["service_tier"] not in (None, "default")):
                raise RuntimeError("Expected standard speed")
        if method == "thread/start" and result.get("serviceTier") not in (None, "default"):
            raise RuntimeError("Unexpected service tier")
        return result


def device():
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    if not re.fullmatch("GPU-[a-f0-9-]{36}", uuid):
        raise RuntimeError("Select exactly one GPU by UUID")
    row = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=name,pci.bus_id,uuid",
                                   "--format=csv,noheader"], text=True)
    name, pci, actual = row.strip().split(", ")
    if name != "NVIDIA GeForce RTX 3090" or uuid != actual:
        raise RuntimeError(row)
    import sapien
    import torch
    if (torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid) != uuid[4:]
            or sapien.Device("cuda:0").pci_string.lower() != pci[-12:].lower()):
        raise RuntimeError("Device mapping mismatch")
    return pci[-12:].lower()


def run(env, args, writer, reviewer):
    from robofactory.planner.motionplanner import PandaArmMotionPlanningSolver

    n, goal = TASKS[args.task]
    obs, _ = env.reset(seed=args.seed)
    base = env.unwrapped
    agents = base.agent.agents if n > 1 else [base.agent]
    names = [f"panda-{i}" for i in range(n)]
    if len(agents) != n or (n > 1 and set(env.action_space.spaces) != set(names)):
        raise RuntimeError("Arm layout mismatch")
    solver = PandaArmMotionPlanningSolver(env, vis=False, is_multi_agent=n > 1,
                                          base_pose=[a.robot.pose for a in agents])
    limit = episode_limit(env, args.task, args.max_sim_steps)
    dt = 1 / base.control_freq
    previous, old, end = None, {}, None
    steps = calls = count = retries = 0
    wait = 0.
    while not end:
        folder = args.output / f"decision_{calls:04d}"
        folder.mkdir()
        arms = [RobotArm(p, a) for p, a in zip(solver.planner, agents)]
        state = {key: dict(q=arm.q.tolist(), tcp=pose(arm.measured), base=pose(arm.base))
                 for key, arm in zip(names, arms)}
        frames = {k: v["rgb"][0].cpu().numpy().copy() for k, v in obs["sensor_data"].items()}
        if set(frames) != camera_names(n, args.wrist_camera or args.acg_wrist):
            raise ValueError(f"Unexpected camera layout: {list(frames)}")
        size = sensor_size(args.resolution)
        if any(frame.shape != (size["height"], size["width"], 3) for frame in frames.values()):
            raise ValueError(f"Unexpected sensor shapes: {[f.shape for f in frames.values()]}")
        images = {k: png(v) for k, v in frames.items()}
        for k, data in images.items():
            (folder / (k + ".png")).write_bytes(data)
        cap = min(50, limit - steps)
        req = dict(goal=goal, arm_order=names, current_state=state, previous=previous,
                   sim_step=steps, max_sim_steps=limit, remaining_sim_steps=limit-steps,
                   control_dt=dt, max_points=cap)
        write_json(folder / "request.json", req)
        if args.smoke:
            point = np.concatenate([np.r_[arm.measured[:3, 3] + [0, 0, .005],
                                          pose(arm.measured)["quaternion_wxyz"], 1.] for arm in arms])
            reply = dict(points=[point.tolist()])
        else:
            payload = {"previous_" + k: v for k, v in old.items()}
            payload.update({"current_" + k: v for k, v in images.items()})
            start = time.monotonic()
            reply = reviewer.review_content(json.dumps(req, allow_nan=False), payload, schema(n, cap))
            wait += time.monotonic() - start
            write_json(folder / "usage.json", dict(total=reviewer.rpc.total, limits=reviewer.rpc.limits))
        calls += 1
        write_json(folder / "review.json", reply)
        for retry in range(3):
            try:
                chunk = validate(reply["points"], n, cap)
                break
            except ValueError as exc:
                if args.smoke or retry == 2:
                    raise
                # Keep the same observation. Never apply malformed commands.
                prompt = f"{exc}. Nothing executed. Return corrected points for the same observation. Use unit wxyz quaternions and grippers in [-1,1]."
                start = time.monotonic()
                reply = reviewer.review_content(prompt, {}, schema(n, cap))
                wait += time.monotonic() - start
                retries += 1
                write_json(folder / f"retry_{retry+1}.json", reply)
                write_json(folder / "usage.json", dict(total=reviewer.rpc.total, limits=reviewer.rpc.limits))
        before = steps
        issued = []
        for targets in chunk:
            count += 1
            issued.append(targets[:, 7].tolist())
            for action in interpolate(arms, agents, targets, dt):
                obs, _, terminated, truncated, info = env.step(dict(zip(names, action)) if n > 1 else action[0])
                steps += 1
                camera = "head_camera_global" if n > 1 else "head_camera"
                writer.append_data(obs["sensor_data"][camera]["rgb"][0].cpu().numpy())
                if bool(info["success"]):
                    end = "success"
                elif terminated:
                    end = "terminated"
                elif truncated or steps >= limit:
                    end = "timeout"
                elif args.smoke:
                    end = "smoke"
                if end:
                    break
            if end:
                break
        previous = dict(state_before=state, executed_points=len(issued), grippers=issued,
                        control_steps=steps-before, end=end)
        write_json(folder / "execution.json", previous)
        old = images
    return dict(success=end == "success", reason=end, steps=steps, limit=limit, waypoints=count,
                calls=0 if args.smoke else calls + retries, retries=retries, wait_s=wait, r1_predictions=0,
                tokens=None if args.smoke else reviewer.rpc.total)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--resolution", choices=RESOLUTIONS, default=RESOLUTIONS[0])
    parser.add_argument("--smoke", action="store_true")
    add_gpt_options(parser)
    parser.add_argument("--r1-port", type=int, help="R1 inference service on localhost")
    parser.add_argument("--r1-prefix", type=int)
    parser.add_argument("--r1-controller", choices=[*CONTROLLERS, *HYBRIDS], default="legacy")
    args = parser.parse_args()
    check_gpt_options(parser, args)
    hybrid = args.r1_controller in HYBRIDS
    dynamic = hybrid and args.r1_controller != "plan_correct"
    if args.r1_prefix is None:
        args.r1_prefix = 50 if hybrid else 10
    if hybrid and (args.r1_prefix != 50 or args.smoke):
        parser.error("Hybrid review requires live GPT and 50 R1 candidates")
    if args.r1_port is None and args.r1_controller != "legacy":
        parser.error("--r1-controller requires --r1-port")
    if args.r1_port is not None and (not 1 <= args.r1_port <= 65535 or not 1 <= args.r1_prefix <= 50
                                     or args.resolution != RESOLUTIONS[0]):
        parser.error("R1 needs a valid port, prefix 1..50 and training cameras at 320x240")
    started = time.monotonic()
    pci = device()
    import gymnasium as gym
    import imageio.v2 as imageio
    import robofactory  # noqa: F401

    args.output.mkdir(parents=True, exist_ok=False)
    meta = dict(task=args.task, seed=args.seed, model=MODEL, effort=EFFORT, smoke=args.smoke,
                resolution=args.resolution, wrist_camera=args.wrist_camera or args.acg_wrist,
                wrist_mount="acg_tcp" if args.acg_wrist else "hand" if args.wrist_camera else None,
                pci=pci, uuid=os.environ["CUDA_VISIBLE_DEVICES"])
    if args.r1_port is not None:
        if hybrid:
            meta.update(policy=R1_CONFIG, controller=args.r1_controller,
                        release_policy="adaptive" if dynamic else "matched50", reviewer_backend="codex")
        else:
            meta.update(model=R1_CONFIG, effort=None, controller=args.r1_controller)
    if args.max_sim_steps is not None:
        meta["max_sim_steps"] = args.max_sim_steps
    if R1_CONFIG == TASK_V2:
        meta.update(account="suger", speed="standard", expert_input="task_goal",
                    configured_checkpoint=os.environ["RF_A1_CHECKPOINT"])
    write_json(args.output / "run.json", meta)
    config = re.sub(r"(?<!^)(?=[A-Z])", "_", args.task).lower()
    if dynamic:
        # RoboFactory scene builders also use NumPy's process-global RNG.
        import random
        import torch
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    with sensor_variant(args.task + "-rf", sensor_size(args.resolution), args.wrist_camera, acg=args.acg_wrist):
        env = gym.make(args.task + "-rf", config=os.path.abspath(f"robofactory/configs/table/{config}.yaml"),
                       max_episode_steps=args.max_sim_steps,
                       obs_mode="rgb", control_mode="pd_joint_pos", render_mode="rgb_array", reward_mode="none",
                       sensor_configs=sensor_size(args.resolution), sim_backend="cpu", render_backend="cuda:0")
    reviewer = None
    try:
        if env.unwrapped._render_device.pci_string.lower() != pci:
            raise RuntimeError("Wrong render device")
        if hybrid:
            if args.r1_controller == "tool_call":
                from .tool_schema import INSTRUCTIONS
            elif args.r1_controller in JOINT:
                from .hybrid import JOINT_INSTRUCTIONS as INSTRUCTIONS
            elif dynamic:
                from .adaptive import INSTRUCTIONS
            else:
                from .hybrid import INSTRUCTIONS
            instructions = INSTRUCTIONS + WRIST_PROMPT if args.acg_wrist else INSTRUCTIONS
            if args.r1_controller in GATED:
                instructions = instructions.replace("Alternate PLAN and REVIEW.", "PLAN every round. REVIEW on request.") + CONTEXT
            if args.r1_controller == risk.CONTROLLER:
                instructions += risk.INSTRUCTIONS
            if args.r1_controller == semantic.CONTROLLER:
                instructions += semantic.INSTRUCTIONS
            if args.r1_controller == temporal.CONTROLLER:
                instructions += temporal.INSTRUCTIONS
            factory = A1Meter if R1_CONFIG == TASK_V2 else Meter
            reviewer = CodexReviewer(args.output, 600, factory=factory, instructions=instructions)
        elif args.r1_port is None and not args.smoke:
            instructions = PROMPT + WRIST_PROMPT if meta["wrist_camera"] else PROMPT
            reviewer = CodexReviewer(args.output, 600, factory=Meter, instructions=instructions)
        with imageio.get_writer(str(args.output / "episode.mp4"), fps=env.unwrapped.control_freq,
                                macro_block_size=2) as writer:
            if args.r1_port is not None:
                from .r1 import run_r1
                metrics = run_r1(env, args, writer, reviewer, limit=episode_limit(env, args.task, args.max_sim_steps))
            else:
                metrics = run(env, args, writer, reviewer)
        pending = args.output / "metrics.json.tmp"
        write_json(pending, dict(**meta, **metrics, seconds=time.monotonic()-started))
        pending.replace(args.output / "metrics.json")
    finally:
        if reviewer:
            reviewer.close()
        env.close()


if __name__ == "__main__":
    main()
