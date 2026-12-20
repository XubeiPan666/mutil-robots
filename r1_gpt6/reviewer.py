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
For corrected arms use world-frame offsets (edit) or an absolute TCP target (eef).
The correction magnitude is not clipped by the review protocol. Return valid JSON only. Use zero offsets,
keep and a unit quaternion for unused fields. If the schema includes next_phase,
select it for the next proposal only. Outside schedule mode copy current_phase. In observe
mode report the decision you would make, without controlling execution.
"""
)


def decision_schema(request, *, arm_names=("left", "right")):
    schema = response_schema(request["request_id"])
    fields = schema["properties"]
    fields["mode"]["enum"] = ["student", "edit", "eef"]
    behavior = {"type": "string", "enum": ["follow", "hold", "correct"]}
    fields["arm_behavior"] = {
        "type": "object",
        "additionalProperties": False,
        "required": list(arm_names),
        "properties": dict.fromkeys(arm_names, behavior),
    }
    for key in ("target", "edit"):
        arm = fields[key]["properties"]["left"]
        fields[key]["properties"] = dict.fromkeys(arm_names, arm)
        fields[key]["required"] = list(arm_names)
    if request["stage"] != "plan_correct":
        phases = list(map(int, request["phases"])) if request["stage"] == "schedule" else [request["current_phase"]]
        fields["next_phase"] = {"type": "integer", "enum": phases}
    fields["steps"]["maximum"] = request["prefix_cap"]
    if request.get("release_policy") == "matched50":
        cap = request["prefix_cap"]
        fields["steps"]["minimum"] = cap
        fields["correct_steps"] = {"type": "integer", "minimum": 0, "maximum": cap}
    schema["required"] = list(fields)
    return schema


def review_prompt(request):
    cap = request["prefix_cap"]
    # The public benchmark condition and success requirements are part of the
    # task contract. Free planning intentionally omits a fixed phase table.
    visible = {key: value for key, value in request.items() if key != "seed"}
    if request["stage"] == "plan_correct":
        visible["operation"] = "REVIEW"
    if request.get("release_policy") == "matched50":
        return (f"All modes must release exactly {cap} waypoints. For student use correct_steps=0. "
                f"For edit/eef choose correct_steps from 1 to {cap}. Apply changes only to that prefix; "
                "the remaining waypoints follow the original R1 joint and gripper targets. "
                "Consider how the trajectory rejoins the original targets.\n"
                + json.dumps(visible, allow_nan=False))
    return (f"Choose steps this turn: student/edit/eef 1..{cap}.\n"
            + json.dumps(visible, allow_nan=False))


def png(image):
    output = BytesIO()
    Image.fromarray(image).convert("RGB").save(output, format="PNG")
    return output.getvalue()


class ApiReviewer:
    def __init__(self, timeout=300, *, instructions=INSTRUCTIONS):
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
        self.instructions = instructions
        self.previous_response_id = None

    def review(self, request, images):
        return self.review_content(review_prompt(request), images, decision_schema(request))

    def review_content(self, prompt, images, schema):
        content = [{"type": "input_text", "text": prompt}]
        for label, data in images.items():
            content.append({"type": "input_text", "text": label})
            image_url = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
            content.append({"type": "input_image", "image_url": image_url})
        payload = dict(
            model=MODEL,
            reasoning={"effort": EFFORT},
            instructions=self.instructions,
            input=[{"role": "user", "content": content}],
            text={"format": {"type": "json_schema", "name": "r1_decision", "strict": True,
                             "schema": schema}},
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
    def __init__(self, directory, timeout=300, factory=StdioAppServer, *, instructions=INSTRUCTIONS):
        self.cwd = Path(directory).resolve()
        self.timeout = timeout
        self.factory = factory
        self.rpc = None
        self._check_codex_home()
        last_error = None
        for attempt in range(2):
            self.rpc = factory([shutil.which("codex") or "codex", "app-server", "--stdio"], self.cwd)
            try:
                self._initialize(instructions)
                break
            except BaseException as error:
                last_error = error
                self.close()
                if attempt == 0:
                    time.sleep(0.5)
        else:
            raise RuntimeError(
                "Codex app-server failed to initialize after 2 attempts. "
                "Check CODEX_HOME/auth.json, proxy connectivity and reviewer.stderr.log. "
                f"Original error: {last_error}"
            ) from last_error

    def _check_codex_home(self):
        """Fail early with a useful message instead of a vague stdout-closed RPC error."""
        configured = os.environ.get("CODEX_HOME")
        if not configured:
            return
        home = Path(configured).expanduser()
        if not home.is_dir():
            raise RuntimeError(f"CODEX_HOME does not exist: {home}")
        if not (home / "auth.json").is_file():
            raise RuntimeError(f"CODEX_HOME is missing auth.json: {home}")

    def _initialize(self, instructions):
        self.rpc.request(
            "initialize",
            dict(clientInfo=dict(name="r1-review", version="1"), capabilities=dict(experimentalApi=True)),
            self.timeout,
        )
        self.rpc.notify("initialized", {})
        account = self.rpc.request("account/read", {"refreshToken": False}, self.timeout)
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
                developerInstructions=instructions,
            ),
            self.timeout,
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

    def review(self, request, images):
        return self.review_content(review_prompt(request), images, decision_schema(request))

    def review_content(self, prompt, images, schema):
        content = [{"type": "text", "text": prompt}]
        for label, data in images.items():
            content.append({"type": "text", "text": label})
            content.append({"type": "image", "url": "data:image/png;base64," + base64.b64encode(data).decode("ascii")})
        start = self.rpc.request(
            "turn/start",
            dict(
                threadId=self.thread, model=MODEL, effort=EFFORT, input=content, outputSchema=schema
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
                if item["type"] not in ("userMessage", "reasoning", "agentMessage", "contextCompaction"):
                    raise RuntimeError("Unexpected reviewer operation: " + item["type"])
                if method == "item/completed" and item["type"] == "agentMessage":
                    answer = item["text"]
            if method == "turn/completed" and params["turn"]["id"] == turn:
                if params["turn"]["status"] != "completed" or not answer:
                    raise RuntimeError("Codex review failed: " + str(params["turn"].get("error")))
                return json.loads(answer)

    def close(self):
        if self.rpc is not None:
            self.rpc.close()
