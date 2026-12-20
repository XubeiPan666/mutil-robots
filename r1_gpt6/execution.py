"""Execute policy chunks while retaining the evaluator's phase and scoring logic."""

import numpy as np

from script.MACG.eval_common.eval_hooks import finalize_episode_metrics, sample_progress

from .controller import PLANNING_STAGES

ARMS = ("panda-0", "panda-1")


def flag(value):
    return bool(value)


def waypoint_commands(planner, start, target):
    try:
        _, positions, *_ = planner.TOPP(np.vstack((start, target[:7])), 0.05, verbose=True)
    except Exception as exc:
        print(f"Planner error: {exc}")
        positions = None
    if not isinstance(positions, np.ndarray) or not len(positions):
        return target[None, :]
    return np.column_stack((positions, np.full(len(positions), target[7])))


def run_episode(args, env, planner, env_id, tracker, hybrid, phase, phases, example,
                update_phase, infer, build_input, build_prompt, waypoint_budget, max_sim_steps):
    steps = waypoints = predictions = 0
    end_reason = None
    try:
        while end_reason is None:
            if hybrid.stage in PLANNING_STAGES:
                example["task"] = hybrid.plan_instructions(
                    planner, example, steps, max_sim_steps,
                    current_phase=phase, phases=phases,
                )
            candidate = None
            if hybrid.needs_r1():
                candidate = np.asarray(infer(example)["actions"])
                predictions += 1
            selected = hybrid.select(
                planner, example, candidate, phase, phases, waypoint_budget - waypoints,
                sim_step=steps, max_sim_steps=max_sim_steps, control_freq=env.unwrapped.control_freq,
            )
            grippers = {"left": [], "right": []}
            start_steps = steps
            start_waypoints = waypoints
            corrections = hybrid.corrections
            for i, target in enumerate(selected):
                if i == 0 or corrections:
                    measured = [env.get_obs()["agent"][arm]["qpos"].squeeze(0)[:-2].numpy()
                                for arm in ARMS]
                if corrections:
                    hybrid.resolve_waypoint(i, measured)
                paths = []
                for arm_index in range(2):
                    offset = arm_index * 8
                    start = (measured[arm_index] if i == 0 or arm_index in corrections
                             else selected[i - 1, offset:offset + 7])
                    paths.append(waypoint_commands(planner.planner[arm_index], start, target[offset:offset + 8]))
                waypoints += 1
                for j in range(max(map(len, paths))):
                    controls = [path[min(j, len(path) - 1)] for path in paths]
                    observation, _, terminated, truncated, info = env.step(dict(zip(ARMS, controls)))
                    steps += 1
                    sample_progress(tracker, info, observation)
                    for side, command in zip(grippers, controls):
                        grippers[side].append(float(command[-1]))
                    if flag(info.get("success", False)):
                        end_reason = "success"
                    elif flag(terminated):
                        end_reason = "terminated"
                    elif steps >= max_sim_steps:
                        end_reason = "max_sim_steps"
                    elif flag(truncated):
                        end_reason = "truncated"
                    if end_reason:
                        break
                if end_reason:
                    break
            if waypoints >= waypoint_budget and end_reason is None:
                end_reason = "max_waypoints"
            hybrid.record_execution(
                waypoints - start_waypoints, steps - start_steps, end_reason is not None,
                *controls, grippers, flag(info.get("success", False)), flag(terminated), flag(truncated),
            )
            if end_reason:
                break
            if hybrid.stage in PLANNING_STAGES:
                # Keep the legacy phase value coherent for plan_only and
                # phase-guided callers. Free plan_correct does not expose this
                # value to GPT, but still updates it for archived diagnostics.
                if waypoints // 50 > start_waypoints // 50:
                    phase = update_phase(observation, info, waypoints // 50)
                example = build_input(observation, *controls, "")
                continue
            if hybrid.stage == "schedule":
                phase = hybrid.next_phase
            elif waypoints // 50 > start_waypoints // 50:
                phase = update_phase(observation, info, waypoints // 50)
            example = build_input(observation, *controls, build_prompt(phase, phases))

        metrics = finalize_episode_metrics(
            tracker, task_success=end_reason == "success",
            seed=args.seed[0] if isinstance(args.seed, list) else args.seed,
            env_id=env_id, status=args.status, phase_config=args.phase_config,
            policy_steps=hybrid.index if hybrid.stage == "generate" else predictions,
        )
        metrics.update(end_reason=end_reason, sim_steps=steps, max_sim_steps=max_sim_steps,
                       policy_waypoints=waypoints, max_waypoints=waypoint_budget, r1_predictions=predictions)
        if hybrid.stage == "generate":
            metrics["gpt_calls"] = hybrid.index
        if hybrid.stage in PLANNING_STAGES:
            reviews = hybrid.index if hybrid.stage == "plan_correct" else 0
            metrics.update(instruction_source="gpt", gpt_plans=predictions, gpt_reviews=reviews,
                           gpt_calls=predictions + reviews)
        return metrics
    finally:
        env.close()
