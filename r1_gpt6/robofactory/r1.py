"""Closed-loop R1 rollout for the original RoboFactory simulator."""
import io
import os

import numpy as np

from ..controller import write_json
from . import semantic, serve_r1, temporal
from .phases import CONTROLLERS
from .tasks import TASKS
from .risk import CONTROLLER
from .uncertainty import GATED, HYBRIDS, JOINT, SAMPLES, draw_ids
from .wrist_camera import camera_names


def proprio(obs, names):
    agent = obs["agent"]
    rows = []
    for name in names:
        q = (agent[name] if len(names) > 1 else agent)["qpos"][0].cpu().numpy()
        rows.append(np.r_[q[:7], q[7:9].sum()])
    states = np.asarray(rows, dtype=np.float32)
    if not np.isfinite(states).all():
        raise ValueError("Invalid joint observation")
    return states


def frames(obs, n):
    views = ["head_camera"] if n == 1 else ["head_camera_global"] + [f"head_camera_agent{i}" for i in range(n)]
    return np.stack([obs["sensor_data"][name]["rgb"][0].cpu().numpy() for name in views])


def infer(session, args, state, cameras, prompts, draw, *, arm_indices=None):
    payload = io.BytesIO()
    subset = {} if arm_indices is None else dict(arm_indices=arm_indices)
    task_level = serve_r1.CONFIG == serve_r1.TASK_V2
    if task_level:
        serve_r1.validate_task_prompts(args.task, len(state), prompts)
        subset["task"] = args.task
    np.savez(payload, states=state, cameras=cameras, prompts=prompts,
             seed=args.seed, decision=draw, **subset)
    response = session.post(f"http://127.0.0.1:{args.r1_port}/infer", data=payload.getvalue(), timeout=300)
    response.raise_for_status()
    result = response.json()
    if task_level and (result.get("config") != serve_r1.TASK_V2 or result.get("expert_prompts") != prompts
                       or result.get("checkpoint") != os.environ.get("RF_A1_CHECKPOINT") or not result.get("checkpoint")):
        raise ValueError("A1 expert, checkpoint or task prompt mismatch")
    if not task_level and result.get("config") == serve_r1.TASK_V2:
        raise ValueError("Unexpected A1 response")
    chunk = np.asarray(result["actions"], dtype=np.float32)
    if arm_indices is not None and result.get("arm_indices") != arm_indices:
        raise ValueError("R1 response arm IDs do not match request")
    if chunk.shape != (50, len(prompts), 8) or not np.isfinite(chunk).all():
        raise ValueError("Invalid action response")
    return chunk, result["checkpoint"]


def run_r1(env, args, writer, reviewer=None, *, limit):
    import requests

    n = TASKS[args.task][0]
    names = [f"panda-{i}" for i in range(n)]
    obs, _ = env.reset(seed=args.seed)
    if args.acg_wrist:
        # GPT uses all sensors. Keep frames() restricted to the fixed views used in R1 training.
        sensors = obs["sensor_data"]
        if set(sensors) != camera_names(n, True) or any(v["rgb"].shape[1:] != (240, 320, 3) for v in sensors.values()):
            raise ValueError("Expected fixed and ACG wrist views at 320x240")
    state = proprio(obs, names)
    hybrid = None
    gated = args.r1_controller in GATED
    if args.r1_controller in HYBRIDS:
        from robofactory.planner.motionplanner import PandaArmMotionPlanningSolver
        from .hybrid import Hybrid

        agents = env.unwrapped.agent.agents if n > 1 else [env.unwrapped.agent]
        solver = PandaArmMotionPlanningSolver(env, vis=False, is_multi_agent=n > 1,
                                              base_pose=[a.robot.pose for a in agents])
        if args.r1_controller == "tool_call":
            from .tool_policy import ToolPolicy
            policy_cls = ToolPolicy
        else:
            policy_cls = Hybrid
        hybrid = policy_cls(args.task, reviewer, names, solver, agents, 1 / env.unwrapped.control_freq, limit,
                            dynamic=args.r1_controller != "plan_correct", joint=args.r1_controller in JOINT,
                            risk=args.r1_controller == CONTROLLER, semantic=args.r1_controller == semantic.CONTROLLER,
                            temporal=args.r1_controller == temporal.CONTROLLER)
    else:
        controller = CONTROLLERS[args.r1_controller](args.task, state)
    with requests.Session() as session:
        session.trust_env = False
        steps = calls = 0
        end = None
        while not end:
            folder = args.output / f"decision_{calls:04d}"
            folder.mkdir()
            if args.r1_controller == "tool_call":
                selected = hybrid.decide(session, args, folder, obs, state, steps, calls)
                record = dict(state=state.tolist(), start=steps)
            else:
                prompts = hybrid.plan(folder, obs, steps, calls) if hybrid else controller.phase["prompts"]
                # One optional skill change. Reuse the observation, decision seed and
                # control budget. A skill change always requires a new review.
                cameras = frames(obs, n)
                for after_switch in (False, True):
                    draws = draw_ids(calls) if gated else [calls]
                    samples = []
                    for draw in draws:
                        chunk, checkpoint = infer(session, args, state, cameras, prompts, draw)
                        samples.append(chunk)
                    if gated:
                        chunk, selected = hybrid.screen(np.stack(samples), after_switch=after_switch)
                    else:
                        selected = hybrid.review(chunk, after_switch=after_switch) if hybrid else chunk[:args.r1_prefix]
                    if selected is not None:
                        break
                    np.save(folder / "discarded_prediction.npy", chunk)
                    prompts = [hybrid.prompts[k] for k in names]
                else:
                    raise RuntimeError("Missing review after skill switch")
                record = dict(phase=None if hybrid else controller.index+1, prompts=prompts,
                              state=state.tolist(), start=steps)
                np.save(folder / "prediction.npy", chunk)
            calls += 1
            widths = []
            issued = []
            for index, target in enumerate(selected):
                # Each demonstration row is one pd_joint_pos control step.
                action = target.copy()
                if hybrid:
                    hybrid.resolve(action, index, state)
                action[:, 7] = action[:, 7].clip(-1, 1)
                issued.append(action.copy())
                obs, _, terminated, truncated, info = env.step(dict(zip(names, action)) if n > 1 else action[0])
                steps += 1
                view = "head_camera_global" if n > 1 else "head_camera"
                writer.append_data(obs["sensor_data"][view]["rgb"][0].cpu().numpy())
                state = proprio(obs, names)
                widths.append(state[:, 7].tolist())
                transition = None if hybrid else controller.update(state, action[:, 7])
                # Simulator labels only terminate and score the episode.
                if bool(info["success"]):
                    end = "success"
                elif terminated:
                    end = "terminated"
                elif truncated or steps >= limit:
                    end = "timeout"
                elif args.smoke:
                    end = "smoke"
                if end or transition:
                    break
                if hybrid and hybrid.risk:
                    alert = hybrid.risk.monitor(action[:, 7], state[:, 7])
                    if alert:
                        record["gripper_alert"] = alert
                        break
            record.update(stop=steps, measured_widths=widths, transition=transition, after=state.tolist(),
                          issued_grippers=np.stack(issued)[:, :, 7].tolist())
            if hybrid:
                hybrid.record(issued, record)
            write_json(folder / "execution.json", record)
            if transition:
                print(f"step {steps}: {transition} -> phase {controller.index+1}", flush=True)
    if args.r1_controller == "tool_call":
        return dict(success=end == "success", reason=end, limit=limit, steps=steps,
                    decisions=calls, **hybrid.metrics(calls, end))
    if hybrid:
        metrics = hybrid.metrics(calls)
        if hybrid.semantic:
            metrics["semantic"] = hybrid.semantic.metrics()
        if hybrid.risk:
            metrics["gripper_alerts"] = hybrid.risk.interruptions
        if gated:
            metrics.update(samples_per_proposal=SAMPLES, skipped_reviews=hybrid.skips, local_steps=hybrid.local_steps)
        return dict(success=end == "success", reason=end, limit=limit, steps=steps, waypoints=steps,
                    decisions=calls, r1_predictions=(calls + hybrid.switches)*n*len(draws), checkpoint=checkpoint,
                    prefix=None if hybrid.dynamic else 50,
                    **metrics)
    return dict(success=end == "success", reason=end, limit=limit, steps=steps, waypoints=steps,
                calls=0, retries=0, wait_s=0., tokens=None, decisions=calls, r1_predictions=calls*n,
                last_phase=controller.index+1, checkpoint=checkpoint, prefix=args.r1_prefix)
