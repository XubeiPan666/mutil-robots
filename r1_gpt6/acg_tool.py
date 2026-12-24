"""ACG-Bench adapter for the same ACT -> optional R1 -> TOOL_REVIEW policy as RF."""
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np
import yaml

from .controller import CAMERAS, write_json
from .reviewer import png
from .robofactory.tool_policy import ToolPolicy
from .robofactory import tool_schema
from .tasks import TASKS

NAMES = ("panda-0", "panda-1")
CONFIG = Path(__file__).resolve().parents[1] / "third_party/future-robots-eval/RoboFactory/script/MACG"
NATIVE_STRATEGY = "acg_phase_review"


def _acg_instructions(text):
    return text.replace(
        "head_camera_agentN belongs to panda-N.",
        "global_image is shared. image_agentN is the wrist camera on panda-N."
    ).replace(
        "Each step is one control tick", "Each step is one interpolated waypoint (one or more control ticks)"
    ).replace("per tick", "per waypoint").replace(" ticks, close", " waypoints, close")


TOOL_INSTRUCTIONS = _acg_instructions(tool_schema.INSTRUCTIONS)
PHASE_INSTRUCTIONS = _acg_instructions("\n\n".join((
    tool_schema.CONTROL,
    "Only TOOL_REVIEW is requested. Both arms already have current instructions and R1 proposals. "
    "Check the current images and measurements against the last execution. A new review means the "
    "episode is still unsolved. The assigned instructions are not proof that previous actions succeeded.",
    tool_schema.REVIEW,
)))


def task_spec(task, condition):
    """Only static language is used here. Never query a phase detector or tracker."""
    spec = TASKS[task]
    if condition not in spec.conditions:
        raise ValueError("Unsupported task condition")
    vocab = {name: set() for name in NAMES}
    for variant in spec.conditions:
        path = CONFIG / spec.scene / f"{task}_{variant}.yaml"
        phases = yaml.safe_load(path.read_text(encoding="utf8"))["phase_instructions"]
        for phase in phases.values():
            for i, name in enumerate(NAMES):
                vocab[name].add(phase[f"agent{i}"].strip())
    options = {name: sorted(words) for name, words in vocab.items()}
    sync = condition in ("sync", "syncreorder")
    first, second = (1, 0) if condition in ("reorder", "syncreorder") else (0, 1)
    if task in ("stack_cubes", "stack_bowls", "place_burger_fries"):
        items = {"stack_cubes": ("blue cube", "green cube"), "stack_bowls": ("bowl initially beside panda-0", "bowl initially beside panda-1"),
                 "place_burger_fries": ("burger", "fries")}[task]
        goal = f"Panda-0 handles the {items[0]}, panda-1 the {items[1]}. "
        goal += ("Pick both up concurrently before placing either. " if sync else
                 f"Wait to pick up the {items[second]} until the {items[first]} is placed. ")
        if task == "place_burger_fries":
            goal += f"Place and release both on the central tray, {items[first]} first."
        else:
            base = "marked target" if task == "stack_cubes" else "central tray"
            goal += f"Place the {items[first]} on the {base}, then stack the {items[second]} on it. Release both."
        technique = "Keep any held item secure while waiting. Clear the other gripper before descending."
        if task == "stack_bowls":
            goal += (f" Track identity by robot, not image left/right. Bottom = {items[first]}, "
                     f"top = {items[second]}. The bottom bowl center must be within "
                     "5 cm along world X and 9 cm along world Y of the tray center. "
                     "Nest the top bowl centrally, 2.2 to 4.2 cm above the bottom bowl center "
                     "with horizontal center distance at most about 11.8 cm. Release both rims.")
            technique += (
                " Grasp a rim. The bowl center is offset from the gripper. Align the bowl center, "
                "not the fingers, over the tray center. Verify the bowl travels with the gripper. "
                "After placing the base, verify its centering before stacking. Two separate blue "
                "circles, or a bowl beside the tray, require repositioning. A single visible bowl "
                "does not prove nesting. Look for the other bowl at its original site and on the table. "
                "Use a different wrist viewpoint if occluded."
            )
    elif task == "push_cubes":
        goal = "Panda-0 pushes the blue cube, panda-1 the green cube, both into the marked region. "
        goal += (f"Push concurrently, with panda-{first} taking the lead." if sync else
                 f"Panda-{first} pushes first, then panda-{second}.")
        technique = "Approach from behind each cube and push low across the table without lifting."
    elif task in ("place_object_cabinet", "place_object_bowl_cabinet"):
        item = "bowl" if task == "place_object_bowl_cabinet" else "green box"
        goal = f"Panda-1 pulls the drawer open and holds it. Panda-0 places the {item} inside and releases. "
        goal += ("Pick up the item while grasping the handle." if sync else
                 "Open the drawer before picking up the item.")
        technique = "Maintain the handle grip and clear the drawer rim before lowering the item."
    elif task == "place_cube_in_bowl":
        goal = "Panda-1 puts the bowl on the central tray. Panda-0 puts the cube inside the placed bowl. "
        goal += "Pick up both concurrently." if sync else "Place the bowl before picking up the cube."
        technique = "Wait for a clear path above the bowl before lowering and releasing the cube."
    elif task == "place_can_basket":
        goal = "Panda-1 lifts and holds the basket. Panda-0 places and releases the can inside it. "
        goal += "Pick up both concurrently." if sync else "Lift the basket before picking up the can."
        technique = "Keep the basket steady and clear its rim before lowering the can."
    else:
        raise ValueError(task)
    return goal, technique, options


class PairedPolicy(ToolPolicy):
    def camera_images(self, obs):
        return {key: png(obs[key]) for key in CAMERAS}

    def predict(self, client, checkpoint, obs, state, index, names, arms, skills):
        # ACG R1 has a fixed two-arm interface. Discard the unrequested side completely.
        request = {k: obs[k] for k in CAMERAS}
        for i in range(2):
            for key in ("joint_position", "gripper_position"):
                field = f"{key}_agent{i}"
                request[field] = obs[field]
        request["task"] = " | ".join(skills.get(k, "Wait for the other robot.") for k in names)
        actions = np.asarray(client.infer(request)["actions"], dtype=float)
        if actions.shape != (50, 16) or not np.isfinite(actions).all():
            raise ValueError("Invalid paired R1 output")
        chunk = actions.reshape(50, 2, 8)
        preview = {}
        for i, k in enumerate(names):
            if k in skills:
                preview[k] = arms[i].preview(chunk[:, i])
            else:
                chunk[:, i] = 0
        return chunk, preview, checkpoint

    def control_ticks(self, selected):
        from .execution import waypoint_commands

        if self.route == "direct":
            yield from selected  # already interpolated by ToolPolicy
            return
        for i, target in enumerate(selected):
            measured = np.stack([np.asarray(a.robot.get_qpos()).reshape(9)[:7] for a in self.agents])
            self.resolve(target, i, measured)
            paths = [waypoint_commands(plan, measured[j] if i == 0 or j in self.corrections
                                       else selected[i-1, j, :7], target[j])
                     for j, plan in enumerate(self.solver.planner)]
            self.points_started += 1
            for tick in range(max(map(len, paths))):
                yield np.stack([p[min(tick, len(p)-1)] for p in paths])


class PhasePolicy(PairedPolicy):
    """Use the evaluator's actual prompt for both arms and skip the GPT ACT turn."""
    strategy = NATIVE_STRATEGY

    def assign(self, phase, prompt):
        parts = [part.strip() for part in prompt.split("|")]
        if len(parts) != len(self.names) or not all(parts):
            raise ValueError("Expected one ACG instruction per arm")
        self.phase = int(phase)
        self.assigned = dict(zip(self.names, parts))

    def _route(self, cap):
        self.route = "call_r1"
        self.arm_routes["r1"] += len(self.names)
        write_json(self.folder / "phase.json", dict(phase=self.phase, instructions=self.assigned))
        return self.assigned, None, None


@dataclass
class ACGTool:
    task: str
    condition: str
    reviewer: object
    client: object
    checkpoint: str
    output: Path
    scheduler: str = "gpt"
    stage = "tool_call"

    def run(self, args, env, planner, env_id, tracker, example, build_input, limit,
            *, phase=None, phases=None, update_phase=None, build_prompt=None):
        from script.MACG.eval_common.eval_hooks import finalize_episode_metrics, sample_progress

        native = self.scheduler == "acg"
        if native and (phase is None or not phases or update_phase is None or build_prompt is None):
            raise ValueError("Missing ACG evaluator phase callbacks")
        policy_cls = PhasePolicy if native else PairedPolicy
        policy = policy_cls(self.task, self.reviewer, list(NAMES), planner, planner.env_agent,
                            1. / env.unwrapped.control_freq, limit, dynamic=True,
                            task_spec=task_spec(self.task, self.condition))
        started = monotonic()
        steps = decisions = waypoints = 0
        end = None
        while not end:
            folder = self.output / f"decision_{decisions:04d}"
            folder.mkdir()
            if native:
                policy.assign(phase, build_prompt(phase, phases))
            selected = policy.decide(self.client, self.checkpoint, folder, example, None, steps, decisions)
            issued = []
            for command in policy.control_ticks(selected):
                command[:, 7] = command[:, 7].clip(-1, 1)
                obs, _, terminated, truncated, info = env.step(dict(zip(NAMES, command)))
                steps += 1
                issued.append(command.copy())
                sample_progress(tracker, info, obs)
                if bool(info.get("success", False)):
                    end = "success"
                elif bool(terminated):
                    end = "terminated"
                elif steps >= limit:
                    end = "max_sim_steps"
                elif bool(truncated):
                    end = "truncated"
                if end:
                    break
            if not issued:
                raise RuntimeError("Empty ACG execution")
            record = dict(start=steps-len(issued), stop=steps, issued_grippers=[x[:, 7].tolist() for x in issued],
                          executed_waypoints=policy.points_started, success=end == "success",
                          terminated=bool(terminated), truncated=bool(truncated), end_reason=end)
            policy.record(issued, record)
            write_json(folder / "execution.json", record)
            decisions += 1
            previous_count = waypoints
            waypoints += policy.points_started
            if not end:
                # Match the existing ACG evaluator cadence even for short GPT prefixes.
                if native and waypoints // 50 > previous_count // 50:
                    phase = update_phase(obs, info, waypoints // 50)
                example = build_input(obs, *issued[-1], build_prompt(phase, phases) if native else "")
        metrics = finalize_episode_metrics(
            tracker, task_success=end == "success", seed=args.seed[0] if isinstance(args.seed, list) else args.seed,
            env_id=env_id, status=args.status, phase_config=args.phase_config, policy_steps=decisions)
        metrics.update(policy.metrics(decisions, end))
        metrics.update(stage=self.stage, scheduler=self.scheduler, end_reason=end, sim_steps=steps, max_sim_steps=limit,
                       policy_waypoints=waypoints, gpt_calls=policy.calls, r1_arm_proposals=metrics["r1_predictions"],
                       r1_predictions=policy.tool_calls, elapsed_s=monotonic()-started)
        return metrics
