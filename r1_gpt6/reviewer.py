"""Episode-scoped multimodal reviewers for Codex and the OpenAI Responses API."""

import base64
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import time

from PIL import Image
import requests

from .upstream.gate_assessment import GATE_INSTRUCTION
from .upstream.schema import response_schema
from .upstream.transport import StdioAppServer

MODEL = os.environ.get("R1_GPT_MODEL", "gpt-6.2-sol")
EFFORT = os.environ.get("R1_GPT_EFFORT", "high")
INSTRUCTIONS = (
    GATE_INSTRUCTION
    + """
Review the two R1 proposals as a pair. Left means panda-0 and right means panda-1
(the labels do not describe their location in an image). All TCP coordinates
use the same simulation world frame, metres and wxyz. Joint targets are absolute
radians. Negative gripper command closes, positive opens. Use only supplied
RGB images, measurements, instructions and proposal. Do not use tools.
Review both complete 50-waypoint previews. Choose an integer steps count:
follow the release rule and the step_limits included in each request.
Each waypoint can require several environment control steps. Compare previous_ images
(before the preceding action) with current_ images (after it).
For student use follow/follow. For edit/eef label each arm follow, hold or
correct. Hold freezes its measured joints and keeps its gripper command.
For corrected arms use world-frame offsets (edit) or a nearby absolute TCP
position (eef); max 0.05 m, 0.35 rad. Return valid JSON only. Use zero offsets
and keep for unused fields. Where the schema asks for a quaternion, use a
unit quaternion. Select next_phase for the next
proposal only; outside schedule mode it must equal current_phase. In observe
mode report the decision you would make, without controlling execution.
"""
)


def decision_schema(request):
    schema = response_schema(request["request_id"])
    fields = schema["properties"]
    fields["mode"]["enum"] = ["student", "edit", "eef"]
    behavior = {"type": "string", "enum": ["follow", "hold", "correct"]}
    fields["arm_behavior"] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["left", "right"],
        "properties": {"left": behavior, "right": behavior},
    }
    phases = list(map(int, request["phases"])) if request["stage"] == "schedule" else [request["current_phase"]]
    fields["next_phase"] = {"type": "integer", "enum": phases}
    fields["steps"]["maximum"] = request["prefix_cap"]
    if request.get("release_policy") == "matched50":
        cap = request["prefix_cap"]
        fields["steps"]["minimum"] = cap
        fields["correct_steps"] = {"type": "integer", "minimum": 0, "maximum": cap}
        rotation_vector = fields["edit"]["properties"]["left"]["properties"]["delta_rotation_vector"]
        orientation = {"anyOf": [
            {"type": "string", "enum": ["keep"]},
            {"type": "object", "additionalProperties": False, "required": ["delta_rotation_vector"],
             "properties": {"delta_rotation_vector": rotation_vector}},
        ]}
        target = fields["target"]["properties"]["left"]
        props = {k: v for k, v in target["properties"].items() if k != "quaternion_wxyz"}
        props["orientation"] = orientation
        arm_target = {**target, "properties": props, "required": list(props)}
        fields["target"]["properties"] = {"left": arm_target, "right": arm_target}
    schema["required"] = list(fields)
    return schema


def review_prompt(request):
    cap = request["prefix_cap"]
    visible = {key: value for key, value in request.items() if key not in ("condition", "seed")}
    if request["stage"] != "schedule":
        visible.pop("phases", None)
    if request.get("release_policy") == "matched50":
        return (f"All modes must release exactly {cap} waypoints. For student use correct_steps=0. "
                f"For edit/eef choose correct_steps from 1 to {cap}. Apply changes only to that prefix; "
                "the remaining waypoints follow the original R1 joint and gripper targets. "
                "For eef use an absolute world position and choose target.orientation per arm. "
                'Use "keep" to keep that arm\'s measured TCP orientation at the start of this chunk, '
                'including for translation-only moves. Use "keep" for unused targets. '
                'Only if rotation is needed, use {"delta_rotation_vector":[rx,ry,rz]} relative to that '
                "measured orientation, applied once in world axes for the entire prefix. "
                "Do not output absolute quaternions. For edit a zero delta_rotation_vector preserves "
                "the R1 orientation at each waypoint. Rotation vectors are axis times angle in radians, "
                "with total norm at most 0.35. "
                "Consider how the trajectory rejoins the original targets.\n"
                + json.dumps(visible, allow_nan=False))
    return (f"Choose steps this turn: student 1..{cap}, edit/eef 1..{min(5, cap)}.\n"
            + json.dumps(visible, allow_nan=False))


def png(image):
    output = BytesIO()
    Image.fromarray(image).convert("RGB").save(output, format="PNG")
    return output.getvalue()


class ApiReviewer:
    def __init__(self, timeout=300):
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("--reviewer api requires OPENAI_API_KEY in the evaluation environment")
        # An explicit auth handler takes precedence over ~/.netrc while allowing the cluster HTTPS proxy.
        def bearer_auth(prepared):
            prepared.headers["Authorization"] = "Bearer " + key
            return prepared

        self.session = requests.Session()
        self.session.auth = bearer_auth
        self.timeout = timeout
        self.previous_response_id = None

    def review(self, request, images):
        content = [{"type": "input_text", "text": review_prompt(request)}]
        for label, data in images.items():
            content.append({"type": "input_text", "text": label})
            image_url = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
            content.append({"type": "input_image", "image_url": image_url})
        payload = dict(
            model=MODEL,
            reasoning={"effort": EFFORT},
            instructions=INSTRUCTIONS,
            input=[{"role": "user", "content": content}],
            text={"format": {"type": "json_schema", "name": "r1_decision", "strict": True,
                             "schema": decision_schema(request)}},
            store=True,
        )
        if self.previous_response_id:
            payload["previous_response_id"] = self.previous_response_id
        response = self.session.post(
            "https://api.openai.com/v1/responses", json=payload, timeout=(10, self.timeout), allow_redirects=False
        )
        if response.status_code != 200:
            # Authentication errors can echo credentials in their response body.
            raise RuntimeError(f"OpenAI review failed: HTTP {response.status_code}, "
                               f"request ID {response.headers.get('x-request-id', 'unknown')}")
        result = response.json()
        if result.get("status") != "completed":
            raise RuntimeError("OpenAI review did not complete")
        messages = [item for item in result["output"] if item["type"] != "reasoning"]
        if len(messages) != 1 or messages[0]["type"] != "message" or messages[0].get("role") != "assistant":
            raise RuntimeError("Expected one assistant decision from OpenAI")
        parts = messages[0]["content"]
        if len(parts) != 1 or parts[0]["type"] != "output_text":
            raise RuntimeError("OpenAI returned no decision text (possibly a refusal)")
        decision = json.loads(parts[0]["text"])
        self.previous_response_id = result["id"]
        return decision

    def close(self):
        self.session.close()


class CodexReviewer:
    def __init__(self, directory, timeout=300, factory=StdioAppServer):
        self.cwd = Path(directory).resolve()
        self.timeout = timeout
        self.rpc = factory([shutil.which("codex") or "codex", "app-server", "--stdio"], self.cwd)
        try:
            self.rpc.request(
                "initialize",
                dict(clientInfo=dict(name="r1-review", version="1"), capabilities=dict(experimentalApi=True)),
                timeout,
            )
            self.rpc.notify("initialized", {})
            account = self.rpc.request("account/read", {"refreshToken": False}, timeout)
            if (account.get("account") or {}).get("type") != "chatgpt":
                raise RuntimeError("Use a personal ChatGPT login in the local Codex CLI.")
            result = self.rpc.request(
                "thread/start",
                dict(
                    cwd=str(self.cwd),
                    model=MODEL,
                    modelProvider="openai",
                    config=dict(model_reasoning_effort=EFFORT),
                    ephemeral=True,
                    sandbox="read-only",
                    approvalPolicy="never",
                    allowProviderModelFallback=False,
                    developerInstructions=INSTRUCTIONS,
                ),
                timeout,
            )
            if (result.get("model"), result.get("modelProvider"), result.get("reasoningEffort")) != (
                MODEL,
                "openai",
                EFFORT,
            ):
                raise RuntimeError(
                    "Unexpected Codex model or effort: " + str((result.get("model"), result.get("reasoningEffort")))
                )
            self.thread = result["thread"]["id"]
        except BaseException:
            self.close()
            raise

    def review(self, request, images):
        content = [{"type": "text", "text": review_prompt(request)}]
        for label, data in images.items():
            content.append({"type": "text", "text": label})
            content.append({"type": "image", "url": "data:image/png;base64," + base64.b64encode(data).decode("ascii")})
        start = self.rpc.request(
            "turn/start",
            dict(
                threadId=self.thread, model=MODEL, effort=EFFORT, input=content, outputSchema=decision_schema(request)
            ),
            self.timeout,
        )
        turn = start["turn"]["id"]
        deadline = time.monotonic() + self.timeout
        answer = None
        while True:
            msg = self.rpc.next_message(max(0, deadline - time.monotonic()))
            method, params = msg.get("method"), msg.get("params", {})
            if "id" in msg:
                raise RuntimeError("Reviewer requested unsupported client interaction: " + str(method))
            if params.get("threadId", self.thread) != self.thread or params.get("turnId", turn) != turn:
                continue
            if method == "model/rerouted":
                raise RuntimeError("Codex rerouted the requested reviewer model")
            if method in ("item/started", "item/completed"):
                item = params["item"]
                if item["type"] not in ("userMessage", "reasoning", "agentMessage"):
                    raise RuntimeError("Unexpected reviewer operation: " + item["type"])
                if method == "item/completed" and item["type"] == "agentMessage":
                    answer = item["text"]
            if method == "turn/completed" and params["turn"]["id"] == turn:
                if params["turn"]["status"] != "completed" or not answer:
                    raise RuntimeError("Codex review failed: " + str(params["turn"].get("error")))
                return json.loads(answer)

    def close(self):
        self.rpc.close()
