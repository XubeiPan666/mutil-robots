"""ACG-Bench adapter for the same ACT -> optional R1 -> TOOL_REVIEW policy as RF."""
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np
import yaml

from .controller import CAMERAS, write_json
from .generate import GENERATION_INSTRUCTIONS, MAX_WAYPOINTS_PER_TURN, generation_schema
from .reviewer import png
from .robofactory import generate
from .robofactory.tool_policy import ToolPolicy
from .robofactory.tool_schema import INSTRUCTIONS, task_text
from .tasks import TASKS

NAMES = ("panda-0", "panda-1")
CONFIG = Path(__file__).resolve().parents[1] / "third_party/future-robots-eval/RoboFactory/script/MACG"
TOOL_INSTRUCTIONS = INSTRUCTIONS.replace(
    "head_camera_agentN belongs to panda-N.",
    "global_image is shared. image_agentN is the wrist camera on panda-N. "
    "Every new ACT means the episode is still unsolved. Success ends execution automatically. "
    "If the scene looks finished, recheck both wrist views and the global view for a missed condition. "
    "Use measured poses, not intended waypoints, to assess what actually happened."
).replace(
    "Each step is one control tick", "Each step is one interpolated waypoint (one or more control ticks)"
).replace("per tick", "per waypoint").replace(" ticks, close", " waypoints, close")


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
        items = {"stack_cubes": ("blue cube", "green cube"), "stack_bowls": ("left bowl", "right bowl"),
                 "place_burger_fries": ("burger", "fries")}[task]
        roles = f"Panda-0 handles the {items[0]}, panda-1 the {items[1]}. "
        roles += ("Pick both up concurrently before placing either." if sync else
                  f"Wait to pick up the {items[second]} until the {items[first]} is placed.")
        technique = "Keep any held item secure while waiting. Clear the other gripper before descending."
        if task == "place_burger_fries":
            goal = (f"Place and release both on the central tray, {items[first]} first. "
                    "Keep both centers within 5 cm in world X and 9 cm in Y of the tray center.")
            technique += (
                " Align the pads with opposing faces of the fries carton body below the protruding fries. "
                "Check wrist orientation and depth, then confirm the carton follows a short lift."
            )
            recovery = (
                "After a miss, lift clear and relocate the carton. Change wrist angle or pinch height. "
                "If it slides away, approach from the far side when reachable to avoid pushing it "
                "farther out of reach. Preserve the other grasp or placed item."
            )
        else:
            base = "marked target" if task == "stack_cubes" else "central tray"
            goal = f"Place the {items[first]} on the {base}, then stack the {items[second]} on it. Release both."
            recovery = "Check the lower object's position first. Recenter it if shifted before retrying the stack."
        if task == "stack_bowls":
            goal += (f" Track identity by original side. Bottom = original {items[first]}, "
                     f"top = original {items[second]}. The bottom bowl center must be within "
                     "5 cm along world X and 9 cm along world Y of the tray center. "
                     "Nest the top bowl centrally, 2.2 to 4.2 cm above the bottom bowl center "
                     "with horizontal center distance at most about 11.8 cm. Release both rims.")
            technique += (
                " Grasp a rim. The bowl center is offset from the gripper. Align the bowl center, "
                "not the fingers, over the tray center. Verify the bowl travels with the gripper. "
                "After placing the base, verify its centering before stacking. Two separate blue "
                "circles, or a bowl beside the tray, require repositioning. A single visible bowl "
                "does not prove nesting. Look for the other bowl at its original site and on the table. "
                "Use a different wrist viewpoint if occluded. In direct or generate, approach closed, "
                "then open at the same pose. If over 2 cm away, the executor keeps the grip, "
                "advances one bounded waypoint and returns for replanning. Do not assume release."
            )
    elif task == "push_cubes":
        goal = "Both cubes rest inside the marked region on the table."
        roles = "Panda-0 pushes the blue cube, panda-1 the green cube. "
        roles += (f"Push concurrently, with panda-{first} taking the lead." if sync else
                  f"Panda-{first} pushes first, then panda-{second}.")
        technique = "Approach from behind along the cube-to-goal line. Push low against the side without lifting."
        recovery = ("If a cube drifts sideways or the fingers pass above it, back off. Reposition behind "
                    "its observed center at a lower contact point and redirect without disturbing the other cube.")
    elif task in ("place_object_cabinet", "place_object_bowl_cabinet"):
        item = "bowl" if task == "place_object_bowl_cabinet" else "green box"
        goal = f"Release the {item} inside the open drawer."
        roles = f"Panda-1 pulls the drawer open and holds it. Panda-0 places the {item} inside. "
        roles += ("Pick up the item while grasping the handle." if sync else
                  "Open the drawer before picking up the item.")
        technique = "Maintain the handle grip and clear the drawer rim before lowering the item."
        recovery = "If blocked, adjust the supporting wrist while keeping the drawer open. Recheck the opening."
    elif task == "place_cube_in_bowl":
        goal = "The bowl rests on the central tray with the cube inside it."
        roles = "Panda-1 places the bowl. Panda-0 puts the cube inside the placed bowl. "
        roles += "Pick up both concurrently." if sync else "Place the bowl before picking up the cube."
        technique = "Wait for a clear path above the bowl before lowering and releasing the cube."
        recovery = "If the rim blocks entry, withdraw the bowl arm and realign the cube over the observed opening."
    elif task == "place_can_basket":
        goal = "The can is released inside the lifted basket while panda-1 maintains its grasp."
        roles = "Panda-1 lifts and holds the basket. Panda-0 places and releases the can inside it. "
        roles += "Pick up both concurrently." if sync else "Lift the basket before picking up the can."
        technique = (
            "Keep the lifted basket steady during insertion. Before moving across the rim, "
            "raise the entire can and gripper high enough to clear it. Approach an open side "
            "of the basket away from the handle and Panda-1's gripper. Use the wrist and global "
            "views to check clearance. Lower the can only when aligned over a clear opening, "
            "then release inside the basket."
        )
        recovery = (
            "If the handle or supporting wrist blocks entry, withdraw the can clear of the rim. "
            "Panda-1 can shift, raise or rotate the basket to expose an open side while keeping "
            "its grasp. Do not set it down. Verify support and a gap wide enough for BOTH can "
            "and gripper, then stabilize the basket and reapproach from the clear side."
        )
    else:
        raise ValueError(task)
    return (*task_text(goal, roles, technique, recovery), options)


class PairedPolicy(ToolPolicy):
    deferred = None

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

    def prepare_target(self, target, index, measured):
        self.resolve(target, index, measured)

    def control_ticks(self, selected):
        from .execution import waypoint_commands

        if self.route == "direct":
            yield from selected  # already interpolated by ToolPolicy
            return
        for i, target in enumerate(selected):
            measured = np.stack([np.asarray(a.robot.get_qpos()).reshape(9)[:7] for a in self.agents])
            self.prepare_target(target, i, measured)
            paths = [waypoint_commands(plan, measured[j] if i == 0 or j in self.corrections
                                       else selected[i-1, j, :7], target[j])
                     for j, plan in enumerate(self.solver.planner)]
            self.points_started += 1
            for tick in range(max(map(len, paths))):
                yield np.stack([p[min(tick, len(p)-1)] for p in paths])
            if self.deferred:
                break


class RepeatedHold(ValueError):
    """Both released arms were commanded to wait again after a settling turn."""


class BowlPolicy(PairedPolicy):
    """Protect generated releases and reobserve on tracking lag, without object state."""

    # One Cartesian update is bounded to 2 cm. Replan if opening would precede arrival.
    release_tolerance_m = .02

    def observe(self, folder, obs, steps, index):
        super().observe(folder, obs, steps, index)
        self.deferred = {}
        self.grip = list(self.last_grip)
        self.settling = False
        if self.previous and self.previous["execution"]["settling"]:
            self.state["replan"] = (
                "The last two-arm hold did not finish the task. Do not wait again. "
                "Identify each original bowl in the current images. Reposition a misplaced bowl, "
                "move a wrist for a better view or request an appropriate R1 skill."
            )

    def parse_act(self, req, raw):
        skills, points = super().parse_act(req, raw)
        if points is not None:
            self.settling = all(
                self.grip[i] > 0 and np.all(np.abs(points[:, i, 7] - self.grip[i]) < .01)
                and np.all(np.linalg.norm(points[:, i, :3] - pose["position"], axis=1) < .001)
                and np.all(np.abs(points[:, i, 3:7] @ pose["quaternion_wxyz"]) > np.cos(np.deg2rad(.5)))
                for i, pose in enumerate(req["current_eef"][k] for k in self.names)
            )
            if self.settling and "replan" in req:
                raise RepeatedHold(req["replan"])
        else:
            self.settling = False
        return skills, points

    def check_open(self, i, position, grip):
        if self.grip[i] <= 0 < grip:
            actual = np.asarray(self.agents[i].tcp.pose.p, dtype=float).reshape(3)
            distance = float(np.linalg.norm(actual - position))
            if distance > self.release_tolerance_m:
                self.deferred[self.names[i]] = dict(target_m=np.asarray(position).tolist(), measured_m=actual.tolist(),
                                                    distance_m=distance, action="kept grip, replan")
                return self.grip[i]
        self.grip[i] = float(grip)
        return grip

    def _direct(self, points):
        for targets in points:
            targets = targets.copy()
            for i, target in enumerate(targets):
                target[7] = self.check_open(i, target[:3], target[7])
            self.points_started += 1
            yield from generate.interpolate(self.arms, self.agents, targets, self.dt)
            if self.deferred:
                break

    def prepare_target(self, target, index, measured):
        super().prepare_target(target, index, measured)
        for i, name in enumerate(self.names):
            if self.modes[name] == "generate":
                goal = self.corrections[i][1][index]
                target[i, 7] = self.check_open(i, goal["position"], target[i, 7])

    def record(self, actions, record):
        record.update(deferred_release=self.deferred, settling=self.settling)
        super().record(actions, record)


@dataclass
class ACGTool:
    task: str
    condition: str
    reviewer: object
    client: object
    checkpoint: str
    output: Path
    stage = "tool_call"

    def make_policy(self, planner, dt, limit):
        policy_cls = BowlPolicy if self.task == "stack_bowls" else PairedPolicy
        return policy_cls(self.task, self.reviewer, list(NAMES), planner, planner.env_agent,
                          dt, limit, dynamic=True, task_spec=task_spec(self.task, self.condition))

    def run(self, args, env, planner, env_id, tracker, example, build_input, limit):
        from script.MACG.eval_common.eval_hooks import finalize_episode_metrics, sample_progress

        policy = self.make_policy(planner, 1. / env.unwrapped.control_freq, limit)
        started = monotonic()
        steps = decisions = waypoints = 0
        end = None
        while not end:
            folder = self.output / f"decision_{decisions:04d}"
            folder.mkdir()
            try:
                selected = policy.decide(self.client, self.checkpoint, folder, example, None, steps, decisions)
            except RepeatedHold:
                # Same observation, all retry attempts exhausted. Keep the failure in the denominator.
                end = "repeated_hold"
                break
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
            waypoints += policy.points_started
            if not end:
                example = build_input(obs, *issued[-1], "")
        metrics = finalize_episode_metrics(
            tracker, task_success=end == "success", seed=args.seed[0] if isinstance(args.seed, list) else args.seed,
            env_id=env_id, status=args.status, phase_config=args.phase_config, policy_steps=decisions)
        metrics.update(policy.metrics(decisions, end))
        metrics.update(stage=self.stage, end_reason=end, sim_steps=steps, max_sim_steps=limit,
                       policy_waypoints=waypoints, gpt_calls=policy.calls, r1_arm_proposals=metrics["r1_predictions"],
                       r1_predictions=policy.tool_calls, elapsed_s=monotonic()-started)
        return metrics


PURE_INSTRUCTIONS = GENERATION_INSTRUCTIONS.replace(
    "Follow the supplied current instruction for each arm.",
    "Infer the current phase and choose each arm's actions yourself. "
    "global_image is shared and image_agentN is the wrist view of panda-N.",
)


def basic_goal(task, condition):
    """Static condition only. No oracle phase, arm commands, thresholds or recovery hints."""
    if condition not in TASKS[task].conditions:
        raise ValueError("Unsupported task condition")
    sync = condition in ("sync", "syncreorder")
    reverse = condition in ("reorder", "syncreorder")
    pairs = {"stack_cubes": ("blue cube", "green cube"), "stack_bowls": ("left bowl", "right bowl"),
             "place_burger_fries": ("burger", "fries"), "push_cubes": ("blue cube", "green cube")}
    if task in pairs:
        first, second = reversed(pairs[task]) if reverse else pairs[task]
        if task == "push_cubes":
            timing = "concurrently, leading with" if sync else "in sequence, starting with"
            return f"Push both cubes into the marked region {timing} the {first}."
        if task == "place_burger_fries":
            goal = f"Place both the burger and fries on the central tray, the {first} first."
        else:
            target = "central tray" if task == "stack_bowls" else "marked target"
            goal = f"Stack the {second} on the {first} at the {target}."
        timing = "Pick up both simultaneously." if sync else f"Place the {first} before picking up the {second}."
        return f"{goal} {timing}"
    if task in ("place_object_cabinet", "place_object_bowl_cabinet"):
        item = "green box" if task == "place_object_cabinet" else "bowl"
        timing = "Grasp the handle and item simultaneously." if sync else "Open the drawer before picking up the item."
        return f"Put the {item} inside the drawer. {timing}"
    if task == "place_cube_in_bowl":
        timing = "Pick up both simultaneously." if sync else "Place the bowl before picking up the cube."
        return f"Put the cube inside the bowl on the central tray. {timing}"
    if task == "place_can_basket":
        timing = "Pick up both simultaneously." if sync else "Lift the basket before picking up the can."
        return f"Put the can inside the lifted basket. {timing}"
    raise ValueError(task)


class DirectPolicy(PairedPolicy):
    """Only the Cartesian generator is exposed. Share observation, execution and metering."""

    def decide(self, session, args, folder, obs, state, steps, index):
        if session is not None or args is not None:
            raise ValueError("Pure GPT cannot use R1")
        self.observe(folder, obs, steps, index)
        cap = min(MAX_WAYPOINTS_PER_TURN, self.limit - steps)
        req = dict(self.state, operation="GENERATE", max_points=cap, sim_time_s=steps * self.dt)
        write_json(folder / "request.json", req)
        reply, points = self._request(req, generation_schema(cap),
                                      lambda raw: generate.validate(raw["points"], len(self.names), cap))
        write_json(folder / "review.json", reply)
        self.route = "direct"
        self.prompts = {}
        self.modes = dict.fromkeys(self.names, self.route)
        self.points_started = 0
        self.requested = len(points)
        return self._direct(points)


class PureGPT(ACGTool):
    stage = "pure_gpt"

    def make_policy(self, planner, dt, limit):
        spec = (basic_goal(self.task, self.condition), None, {name: [] for name in NAMES})
        return DirectPolicy(self.task, self.reviewer, list(NAMES), planner, planner.env_agent,
                            dt, limit, task_spec=spec)
