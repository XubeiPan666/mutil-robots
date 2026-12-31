"""Matched per-arm review experiments. Only the visible candidate subset varies."""
from collections import Counter
from contextlib import contextmanager
import copy
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import uuid

from . import adaptive, tool_schema


def arm_requests(state, skills, preview, steps, context, history):
    if context not in ("independent", "joint_context"):
        raise ValueError("Unknown per-arm review context")
    if (not set(skills).issubset(state["arm_order"]) or set(preview) != set(skills)
            or any(len(v) != 50 for v in preview.values())):
        raise ValueError("Expected 50 proposals per delegated arm")
    # Construct every request before calling any reviewer. Never include the plan response,
    # peer corrections, proposal summaries, file names or transport state.
    public = {k: state[k] for k in (
        "task", "arm_order", "step_id", "sim_step", "max_sim_steps", "remaining_sim_steps",
        "control_dt", "previous", "current_state", "current_eef", "previous_gripper_command",
        "current_bases", "skill_guidance",
    ) if k in state}
    requests = {}
    for name in state["arm_order"]:
        if name in skills:
            visible = preview if context == "joint_context" else {name: preview[name]}
            requests[name] = copy.deepcopy(dict(
                public, operation="ARM_REVIEW", stage="plan_correct", request_id=uuid.uuid4().hex,
                target_arm=name, instructions=skills, steps=steps, prefix_cap=steps,
                execution_history=history, student_eef_trajectory=visible,
            ))
    return requests


def arm_schema(req):
    result = adaptive.schema(dict(req, arm_order=[req["target_arm"]]))
    result["properties"]["steps"] = dict(type="integer", enum=[req["steps"]])
    return result


def select_arm(req, reply, chunk, arms):
    name = req["target_arm"]
    index = req["arm_order"].index(name)
    if (set(reply) != {"request_id", "reason", "assessment", "steps", "arms"}
            or reply["steps"] != req["steps"] or set(reply["arms"]) != {name}):
        raise ValueError("Return only the target arm at the locked duration")
    selected, corrections = adaptive.select(dict(req, arm_order=[name]), reply,
                                            chunk[:, index:index+1], [arms[index]])
    return selected[:, 0], corrections.get(0)


class ReviewSessions:
    """Persistent coordinator, fresh ephemeral Codex process per private response.

    The coordinator never handles a trajectory. Its thread sees only ACT and scheduling.
    Stdio logs live outside the episode tree while a session is open.
    """

    def __init__(self, output, reviewer_type, meter, wrist):
        self.output = Path(output)
        self.wrist = wrist
        self.reviewer_type = reviewer_type
        self.meter = meter
        self.done = Counter()
        self.limits = None
        self.private = None
        self.coordinator = self._session(tool_schema.CONTEXT_INSTRUCTIONS)
        self.shared = self.coordinator.__enter__()

    def _factory(self, argv, cwd):
        # Never fall back to a user's default Codex home or to an API key.
        if os.getenv("CODEX_HOME") != "/data6/pxb/codex-homes/suger" or any(
                os.getenv(k) for k in ("OPENAI_API_KEY", "CODEX_API_KEY")):
            raise RuntimeError("Per-arm review requires the suger subscription environment")
        args = ["/data6/pxb/codex-homes/bin/codex-suger"]
        for feature in ("fast_mode", "shell_tool", "unified_exec", "apps", "memories", "multi_agent"):
            args.extend(["-c", f"features.{feature}=false"])
        args.extend(["-c", 'web_search="disabled"', "-c", "project_doc_max_bytes=0",
                     "-c", "mcp_servers={}", *argv[1:]])
        return self.meter(args, cwd)

    @contextmanager
    def _session(self, instructions):
        with tempfile.TemporaryDirectory(prefix="rf-review-") as cwd:
            client = self.reviewer_type(Path(cwd), 600, factory=self._factory,
                                        instructions=instructions + self.wrist)
            try:
                yield client
            finally:
                client.close()
                self.limits = client.rpc.limits or self.limits
                self.done.update({k: v for k, v in (client.rpc.total or {}).items() if isinstance(v, int)})
                for filename in ("transport.jsonl", "stderr.log"):
                    src = Path(cwd) / filename
                    if src.is_file():
                        with (self.output / filename).open("ab") as out:
                            out.write(src.read_bytes())

    @contextmanager
    def isolated(self, *, single=False):
        with self._session(tool_schema.INSTRUCTIONS if single else tool_schema.ARM_INSTRUCTIONS) as client:
            self.private = client
            try:
                yield
            finally:
                self.private = None

    @property
    def rpc(self):
        total = self.done.copy()
        limits = self.limits
        for client in (self.shared, self.private):
            if client is not None:
                total.update({k: v for k, v in (client.rpc.total or {}).items() if isinstance(v, int)})
                limits = client.rpc.limits or limits
        return SimpleNamespace(total=dict(total) or None, limits=limits)

    def review_content(self, prompt, images, schema):
        return (self.private or self.shared).review_content(prompt, images, schema)

    def close(self):
        self.coordinator.__exit__(None, None, None)
        self.shared = None
