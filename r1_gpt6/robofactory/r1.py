"""Closed-loop pure R1 rollout for the original RoboFactory simulator."""
import io

import numpy as np

from ..controller import write_json
from .phases import CONTROLLERS
from .tasks import TASKS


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


def run_r1(env, args, writer):
    import requests
    from mani_skill.utils.registration import REGISTERED_ENVS

    n = TASKS[args.task][0]
    names = [f"panda-{i}" for i in range(n)]
    limit = REGISTERED_ENVS[args.task + "-rf"].max_episode_steps
    obs, _ = env.reset(seed=args.seed)
    state = proprio(obs, names)
    controller = CONTROLLERS[args.r1_controller](args.task, state)
    with requests.Session() as session:
        session.trust_env = False
        steps = calls = 0
        end = None
        while not end:
            folder = args.output / f"decision_{calls:04d}"
            folder.mkdir()
            prompts = controller.phase["prompts"]
            payload = io.BytesIO()
            np.savez(payload, states=state, cameras=frames(obs, n), prompts=prompts,
                     seed=args.seed, decision=calls)
            response = session.post(f"http://127.0.0.1:{args.r1_port}/infer", data=payload.getvalue(), timeout=300)
            response.raise_for_status()
            result = response.json()
            chunk = np.asarray(result["actions"], dtype=np.float32)
            if chunk.shape != (50, n, 8) or not np.isfinite(chunk).all():
                raise ValueError("Invalid action response")
            calls += 1
            before = steps
            record = dict(phase=controller.index+1, prompts=prompts, state=state.tolist(), start=steps)
            np.save(folder / "prediction.npy", chunk)
            widths = []
            for target in chunk[:args.r1_prefix]:
                # Each demonstration row is one pd_joint_pos control step.
                action = target.copy()
                action[:, 7] = action[:, 7].clip(-1, 1)
                obs, _, terminated, truncated, info = env.step(dict(zip(names, action)) if n > 1 else action[0])
                steps += 1
                view = "head_camera_global" if n > 1 else "head_camera"
                writer.append_data(obs["sensor_data"][view]["rgb"][0].cpu().numpy())
                state = proprio(obs, names)
                widths.append(state[:, 7].tolist())
                transition = controller.update(state, action[:, 7])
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
            record.update(stop=steps, measured_widths=widths, transition=transition, after=state.tolist(),
                          issued_grippers=chunk[:steps-before, :, 7].clip(-1, 1).tolist())
            write_json(folder / "execution.json", record)
            if transition:
                print(f"step {steps}: {transition} -> phase {controller.index+1}", flush=True)
    return dict(success=end == "success", reason=end, limit=limit, steps=steps, waypoints=steps,
                calls=0, retries=0, wait_s=0., tokens=None, decisions=calls, r1_predictions=calls*n,
                last_phase=controller.index+1, checkpoint=result["checkpoint"], prefix=args.r1_prefix)
