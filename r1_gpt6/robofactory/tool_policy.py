"""GPT acts directly or requests a single batch of arm-specific proposals before motion."""
from collections import Counter
from contextlib import nullcontext
import json
import time
import uuid

import numpy as np

from ..controller import write_json
from ..kinematics import pose
from . import adaptive, generate, review_context, tool_schema
from .hybrid import Hybrid
from .r1_tool import predict_robot_action
from .tool_guidance import task_guidance


class ToolPolicy(Hybrid):
    predict = staticmethod(predict_robot_action)
    parse_act = staticmethod(tool_schema.parse_act)

    def __init__(self, task, *args, task_spec=None, **kwargs):
        super().__init__(task, *args, task_spec=task_spec, **kwargs)
        if task_spec is None:  # ACG supplies its own condition-specific task text.
            self.goal, self.technique = task_guidance(task)
        self.tool_calls = self.direct_points = self.direct_ticks = self.review_ticks = 0
        self.review_retries = 0
        self.blind_calls = self.blind_retries = self.unreviewed_batches = 0
        self.r1_seconds = 0.
        self.checkpoint = None
        self.skills = Counter()
        self.responses = Counter()
        self.outcomes = Counter()
        self.recovery_outcomes = Counter()
        self.recovering = False
        self.context = "default"
        self.execution_history = []
        self.multi_rounds = self.mixed_rounds = self.arm_reviews = 0

    def _request(self, req, schema, validate):
        """Retry a malformed reply at the same observation, without repeating R1 inference."""
        label = req["operation"]
        prompt = json.dumps(req, allow_nan=False)
        for attempt in range(3):
            raw = self.ask(prompt, self.images if not attempt else {}, schema)
            try:
                return raw, validate(raw)
            except (ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
                suffix = "_" + req["target_arm"] if label == "ARM_REVIEW" else ""
                write_json(self.folder / f"invalid_{label}{suffix}_{attempt}.json", dict(error=str(exc), response=raw))
                if attempt == 2:
                    raise
                self.retries += 1
                if label in ("TOOL_REVIEW", "ARM_REVIEW"):
                    self.review_retries += 1
                elif label == "BLIND_EXECUTE":
                    self.blind_retries += 1
                prompt = f"{label} validation failed: {exc}. Nothing executed. Correct the same response."

    def decide(self, session, args, folder, obs, state, steps, index):
        self.context = getattr(args, "review_context", "default")
        if self.context != "default":
            self.calls_before = self.calls
            self.wait_before = self.wait
        self.observe(folder, obs, steps, index)
        self.state["current_bases"] = {k: pose(a.base) for k, a in zip(self.names, self.arms)}
        cap = min(50, self.limit - steps)
        req = dict(self.state, operation="ACT", request_id=uuid.uuid4().hex,
                   choices=self.options, max_points=cap)
        force_all = getattr(args, "sd", "on") == "off"
        blind = getattr(args, "jar", "on") == "off"
        if force_all:
            if set(self.options) != set(self.names) or not all(self.options.values()):
                raise ValueError("Missing skill vocabulary for one or more arms")
            req["require_all_arms"] = True
            if blind:
                req["choose_steps_now"] = True
        write_json(folder / "request.json", req)
        act, (skills, points) = self._request(
            req, tool_schema.act_schema(req), lambda raw: self.parse_act(req, raw))
        write_json(folder / "act.json", act)
        self.route = act["decision"]["action_type"]
        self.prompts = skills
        self.points_started = 0
        self.corrections = {}
        if self.recovering:
            self.recovery_outcomes[act["previous_outcome"]] += 1
        self.recovering = False
        if self.previous:
            previous = self.previous["action_type"]
            self.outcomes[previous + ":" + act["previous_outcome"]] += 1
            self.recovering = bool(previous == "direct" and act["previous_outcome"] == "failed" and skills)
        if points is not None:
            self.requested = len(points)
            self.modes = dict.fromkeys(self.names, "direct")
            return self._direct(points)

        start = time.monotonic()
        chunk, preview, checkpoint = self.predict(
            session, args, obs, state, index, self.names, self.arms, skills)
        split = self.context != "default" and len(skills) >= 2
        if blind or split:
            if chunk.shape != (50, len(self.names), 8):
                raise ValueError("Expected 50 R1 action rows")
        elif force_all and (set(preview) != set(self.names) or any(len(v) != 50 for v in preview.values())):
            raise ValueError("Joint review requires 50 candidate points for every arm")
        elapsed = time.monotonic() - start
        if self.checkpoint is not None and self.checkpoint != checkpoint:
            raise ValueError("R1 checkpoint changed within episode")
        self.checkpoint = checkpoint
        self.r1_seconds += elapsed
        self.tool_calls += 1
        self.skills.update(skills.values())
        # Keep proposals in memory until the blind response is final. Never pass
        # the current prediction or a preview to the second request or its schema.
        if blind or split:
            self.unreviewed_batches += int(blind)
            self.modes = {k: "raw_r1" if k in skills else "generate" for k in self.names}
            if blind:
                self.responses.update(self.modes[k] for k in skills)
            if force_all:
                self.requested = act["decision"]["steps"]
                selected = chunk[:self.requested].copy()
            else:
                self.blind_calls += 1
                request = dict(self.state, operation="BLIND_EXECUTE", request_id=uuid.uuid4().hex,
                               instructions=skills, prefix_cap=cap,
                               generate_for=[k for k in self.names if k not in skills])
                write_json(folder / "blind_request.json", request)
                reply, (selected, self.corrections) = self._request(
                    request, tool_schema.blind_schema(request),
                    lambda raw: tool_schema.blind_select(request, raw, chunk, self.arms))
                write_json(folder / "blind.json", reply)
                self.requested = reply["steps"]
        if split:
            requests = review_context.arm_requests(
                self.state, skills, preview, self.requested, self.context, self.execution_history)
            replies = {}
            for name, request in requests.items():
                i = self.names.index(name)
                with self.reviewer.isolated():
                    reply, (motion, correction) = self._request(
                        request, review_context.arm_schema(request),
                        lambda raw: review_context.select_arm(request, raw, chunk, self.arms))
                selected[:, i] = motion
                if correction is not None:
                    self.corrections[i] = correction
                replies[name] = reply
                self.modes[name] = reply["arms"][name]["mode"]
            for name in requests:
                write_json(folder / f"review_request_{name}.json", requests[name])
                write_json(folder / f"review_{name}.json", replies[name])
            self.arm_reviews += len(requests)
            self.multi_rounds += 1
            modes = {self.modes[k] for k in skills}
            self.mixed_rounds += int("student" in modes and len(modes) > 1)
            self.responses.update(self.modes[k] for k in skills)
            self.changed += int(modes != {"student"})
        # Save only actual proposals in the same order as the names in instructions.
        np.save(folder / "prediction.npy", chunk[:, [self.names.index(k) for k in skills]])
        write_json(folder / "tool.json", dict(seconds=elapsed, checkpoint=checkpoint, arms=list(skills)))
        if blind or split:
            return selected
        request = dict(self.state, operation="TOOL_REVIEW", stage="plan_correct",
                       release_policy="adaptive", request_id=uuid.uuid4().hex,
                       instructions=skills, prefix_cap=cap, student_eef_trajectory=preview)
        isolated = self.context != "default"
        if isolated:
            request["execution_history"] = self.execution_history
        write_json(folder / "review_request.json", request)
        with self.reviewer.isolated(single=True) if isolated else nullcontext():
            reply, (selected, self.corrections) = self._request(
                request, tool_schema.review_schema(request),
                lambda raw: adaptive.select(request, raw, chunk, self.arms))
        write_json(folder / "review.json", reply)
        self.requested = reply["steps"]
        self.modes = {k: reply["arms"][k]["mode"] for k in self.names}
        self.responses.update(self.modes[k] for k in skills)
        self.changed += int(any(self.modes[k] != "student" for k in skills))
        return selected

    def _direct(self, points):
        for targets in points:
            self.points_started += 1
            yield from generate.interpolate(self.arms, self.agents, targets, self.dt)

    def record(self, actions, record):
        ticks = len(actions)
        if self.route == "direct":
            self.direct_points += self.points_started
            self.direct_ticks += ticks
            record.update(requested_points=self.requested, executed_points=self.points_started)
        else:
            self.review_ticks += ticks
            record.update(requested_steps=self.requested)
        record.update(action_type=self.route, instructions=self.prompts, modes=self.modes, executed_steps=ticks)
        self.last_grip = record["issued_grippers"][-1]
        self.previous = dict(action_type=self.route, current_state=self.state["current_state"],
                             current_eef=self.state["current_eef"], execution=record)
        if self.context != "default":
            with (self.folder.parent / "decisions.jsonl").open("a", encoding="utf-8") as log:
                print(json.dumps(dict(
                    decision=self.state["step_id"], review_context=self.context,
                    start=record["start"], stop=record["stop"], action_type=self.route,
                    skills=self.prompts, modes=self.modes, requested=self.requested,
                    executed_ticks=ticks, calls=self.calls - self.calls_before,
                    wait_s=self.wait - self.wait_before, cumulative_tokens=self.reviewer.rpc.total,
                )), file=log)
            self.execution_history.append(dict(start=record["start"], stop=record["stop"],
                                               instructions=self.prompts, action_type=self.route,
                                               after=record["after"], grip=self.last_grip))
        np.save(self.folder / "selected.npy", np.stack(actions))

    def metrics(self, decisions, end):
        recovery = self.recovery_outcomes.copy()
        if self.recovering:
            recovery["episode_" + end] += 1
        extra = {}
        if self.context != "default":
            extra = dict(multi_candidate_rounds=self.multi_rounds, mixed_keep_change_rounds=self.mixed_rounds,
                         arm_reviews=self.arm_reviews)
        return dict(calls=self.calls, retries=self.retries, wait_s=self.wait, tokens=self.reviewer.rpc.total, **extra,
                    gpt_reviews=(self.tool_calls - self.unreviewed_batches + self.review_retries
                                 + self.arm_reviews - self.multi_rounds),
                    blind_requests=self.blind_calls + self.blind_retries, changed_decisions=self.changed,
                    direct_decisions=decisions - self.tool_calls, tool_calls=self.tool_calls,
                    direct_points=self.direct_points, direct_ticks=self.direct_ticks, tool_ticks=self.review_ticks,
                    r1_predictions=sum(self.skills.values()), checkpoint=self.checkpoint, r1_seconds=self.r1_seconds,
                    tool_skills=dict(self.skills), proposal_modes=dict(self.responses),
                    previous_outcomes=dict(self.outcomes), tool_after_failed_direct=sum(recovery.values()),
                    recovery_outcomes=dict(recovery))
