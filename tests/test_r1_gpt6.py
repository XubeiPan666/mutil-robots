"""Offline contract checks. No credentials, weights, network service or GPU required."""

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Barrier
from types import SimpleNamespace
from urllib.request import ProxyHandler, build_opener

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from r1_gpt6 import R1_CONFIG
from r1_gpt6.controller import ARMS, CAMERAS, Coordinator, apply_decision
from r1_gpt6.kinematics import RobotArm
from r1_gpt6.reviewer import ApiReviewer, CodexReviewer, MODEL, EFFORT, decision_schema
from r1_gpt6.rollout import R1Client
from r1_gpt6.serve import create_app, serve_with_port_file


def test_simultaneous_servers_publish_their_own_bound_ports(tmp_path, monkeypatch):
    from werkzeug.serving import BaseWSGIServer

    ready = Barrier(3, timeout=10)

    def handle_one(server):
        server.timeout = 10
        ready.wait()
        server.handle_request()

    monkeypatch.setattr(BaseWSGIServer, "serve_forever", handle_one)
    http = build_opener(ProxyHandler({}))
    with ThreadPoolExecutor(2) as pool:
        files = [tmp_path / f"server-{i}.port" for i in range(2)]
        futures = [pool.submit(serve_with_port_file, create_app(None, str(i)), 0, path)
                   for i, path in enumerate(files)]
        ready.wait()
        ports = [int(path.read_text()) for path in files]
        assert ports[0] != ports[1]
        for i, port in enumerate(ports):
            with http.open(f"http://127.0.0.1:{port}/health", timeout=5) as response:
                assert json.load(response)["checkpoint"] == str(i)
        for future in futures:
            future.result()


def scene():
    data = {key: np.full((12, 16, 3), i * 50, dtype=np.uint8) for i, key in enumerate(CAMERAS)}
    for i in range(2):
        data[f"joint_position_agent{i}"] = np.arange(7) / 10
        data[f"gripper_position_agent{i}"] = 1.0
    data["task"] = "Pick. | Wait."
    return data


def candidate():
    return np.tile(np.arange(16, dtype=float) / 100, (50, 1))


class FakeArm:
    def __init__(self, planner=None, agent=None):
        self.q = np.zeros(9)
        self.measured = np.eye(4)

    def preview(self, rows):
        return [dict(position=row[:3].tolist(), quaternion_wxyz=[1, 0, 0, 0], gripper_closed=False) for row in rows]

    def bounded_step(self, target, reference):
        return np.r_[target["position"], reference[3:]]


def answer(req):
    return dict(
        request_id=req["request_id"],
        next_phase=req["current_phase"],
        mode="edit",
        steps=min(2, req["prefix_cap"]),
        reason="The two proposed grasps conflict.",
        arm_behavior={"left": "correct", "right": "hold"},
        edit={k: dict(delta_position=[0.02, 0, 0], delta_rotation_vector=[0, 0, 0], gripper="keep") for k in ARMS},
        target={k: dict(position=[0, 0.02, 0], quaternion_wxyz=[1, 0, 0, 0], gripper_closed=True) for k in ARMS},
        assessment=dict(
            task_progress=dict(verified_completed=[], currently_attempting="pick cube", remaining=["stack"]),
            current_subgoal="Pick one cube.",
            expected_next_intent="Separate the arms.",
            predicted_next_intent="Both approach the same object.",
            intent_status="misaligned",
            intent_evidence="The endpoints converge.",
            execution_evidence="Grasp has not been verified.",
            execution_status="not_started" if req["step_id"] == 0 else "uncertain",
        ),
    )


class Review:
    def review(self, req, images):
        assert len(images) == (6 if req["step_id"] else 3)
        assert all("current_" + k in images for k in CAMERAS)
        if req["step_id"]:
            for key in CAMERAS:
                assert images["previous_" + key] == self.last_images["current_" + key]
            previous = req["previous"]
            assert previous["current_eef"] == self.req["current_eef"]
            assert previous["current_state"] == self.req["current_state"]
            assert previous["review"] == self.reply
            assert previous["execution"]["executed_gripper_commands"]["right"] == [0.25]
            assert previous["execution"]["waypoints_started"] == 1
        self.last_images = images
        self.req = req
        self.reply = answer(req)
        if req["stage"] == "schedule":
            self.reply.update(mode="eef", next_phase=2)
        return self.reply


@pytest.mark.parametrize("stage", ["baseline", "prefix", "observe", "correct", "schedule"])
def test_composed_r1_http_review_and_actions(stage, tmp_path):
    # Use real Flask route, serialization and input/response code with a deterministic policy.
    class Policy:
        def infer(self, data, *, noise):
            expected = np.random.default_rng([1000, index]).standard_normal((50, 64), dtype=np.float32)
            np.testing.assert_array_equal(noise, expected)
            assert data["prompt"] == "Pick. | Wait."
            np.testing.assert_array_equal(data["image_agent1"], scene()["image_agent1"])
            return {"actions": candidate()}

    http = create_app(Policy(), "fixture").test_client()

    class Session:
        def get(self, url, **kwargs):
            return self.response(http.get("/health"))

        def post(self, url, json, **kwargs):
            return self.response(http.post("/r1/propose", json=json))

        def response(self, result):
            assert result.status_code == 200
            return SimpleNamespace(raise_for_status=lambda: None, json=result.get_json)

    client = R1Client("http://127.0.0.1")
    client.session = Session()
    assert client.health_check()["config"] == R1_CONFIG
    review = Review()
    control = Coordinator(stage, review, tmp_path, 5, "indomain", 1000, FakeArm)
    # This test preserves the legacy global-mode contract. The production
    # correct path uses the adaptive per-arm contract tested below.
    if stage == "correct":
        control.adaptive_schema = False
    planner = SimpleNamespace(planner=[0, 1], env_agent=[0, 1])
    for index in range(2):
        actions = np.asarray(client.infer(scene())["actions"])
        selected = control.select(planner, scene(), actions, 1, {1: "pick", 2: "place"})
        for j in range(len(selected)):
            control.resolve_waypoint(j, [np.zeros(7), np.zeros(7)])
        if stage in ("observe", "baseline"):
            np.testing.assert_array_equal(selected, actions)
        elif stage == "prefix":
            np.testing.assert_array_equal(selected, actions[:5])
        else:
            assert selected.shape == (2, 16)
            np.testing.assert_allclose(selected[:, 8:15], 0)
            np.testing.assert_allclose(selected[:, 15], 1)
            if stage == "correct":
                np.testing.assert_allclose(selected[:, 0], [0.01, 0.02])
                np.testing.assert_array_equal(selected[:, 7], actions[:2, 7])
            else:
                assert control.next_phase == 2
                np.testing.assert_allclose(selected[:, 1], 0.02)
                np.testing.assert_allclose(selected[:, 7], -1)
        if stage not in ("baseline", "prefix"):
            path = tmp_path / f"decision_{index:04d}"
            assert (path / "global_image.png").is_file()
            control.record_execution(1, 1, False, actions[0, :8], actions[0, 8:],
                                     {"left": [0.75], "right": [0.25]}, False, False, False)
            saved = np.load(path / "selected.npy")
            np.testing.assert_array_equal(saved, selected[:1] if control.corrections else selected)
    if stage == "correct":
        for mutation in (dict(request_id="stale"), dict(next_phase=2), dict(steps=51)):
            with pytest.raises(ValueError):
                apply_decision(review.req, {**review.reply, **mutation}, actions, [FakeArm(), FakeArm()])
        bad = deepcopy(review.reply)
        bad["edit"]["left"]["delta_position"] = [0.06, 0, 0]
        selected, _, _ = apply_decision(review.req, bad, actions, [FakeArm(), FakeArm()])
        assert selected.shape == (2, 16)
        bad = deepcopy(review.reply)
        bad["assessment"]["intent_status"] = "aligned"
        with pytest.raises(ValueError, match="Takeover"):
            apply_decision(review.req, bad, actions, [FakeArm(), FakeArm()])


@pytest.mark.parametrize("mode,n,budget,valid", [
    ("student", 50, 100, True), ("edit", 50, 100, True), ("eef", 50, 100, True),
    ("edit", 51, 100, False), ("student", 51, 100, False), ("student", 3, 2, False),
    ("student", 2, 2, True),
])
def test_correct_outbound_api_preview_and_execution(tmp_path, monkeypatch, mode, n, budget, valid):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test")
    api = ApiReviewer()
    control = Coordinator("correct", api, tmp_path, 1, "indomain", 1000, FakeArm)
    planner = SimpleNamespace(planner=[0, 1], env_agent=[0, 1])
    actions = candidate()

    def respond(url, *, json: dict, **kwargs):
        import json as codec
        content = json["input"][0]["content"]
        limits_text, encoded = content[0]["text"].split("\n", 1)
        req = codec.loads(encoded)
        cap = min(50, budget)
        assert f"student/edit/eef 1..{cap}" in limits_text
        assert json["text"]["format"]["schema"]["properties"]["steps"]["maximum"] == cap
        assert req["remaining_sim_steps"] == 3990 and req["sim_time_s"] == 0.5
        assert req["instructions"] == {"left": "Pick.", "right": "Wait."}
        assert req["previous"] is None and len(content) == 7
        assert all(len(req["student_eef_trajectory"][arm]) == 50 for arm in ARMS)
        reply = answer(req)
        reply.update(mode=mode, steps=n)
        if mode == "student":
            reply["arm_behavior"] = dict.fromkeys(ARMS, "follow")
        message = dict(type="message", role="assistant", content=[dict(type="output_text", text=codec.dumps(reply))])
        return SimpleNamespace(status_code=200, json=lambda: dict(id="offline", status="completed", output=[message]))

    monkeypatch.setattr(api.session, "post", respond)
    def select():
        return control.select(planner, scene(), actions, 1, {1: "pick"}, budget, sim_step=10)

    if valid:
        selected = select()
        for j in range(n):
            control.resolve_waypoint(j, [np.zeros(7), np.zeros(7)])
        assert len(selected) == n
        if mode == "student":
            np.testing.assert_array_equal(selected, actions[:n])
        elif mode == "eef":
            np.testing.assert_array_equal(selected[:, 1], np.full(n, 0.02))
        else:
            np.testing.assert_allclose(selected[:, 0], np.linspace(0.02/n, 0.02, n))
    else:
        limit = min(50, budget)
        with pytest.raises(ValueError, match=f"mode={mode} steps={n} effective_limit={limit}"):
            select()
    api.close()


def test_acg_correct_uses_adaptive_per_arm_schema(tmp_path):
    class AdaptiveReview:
        def review_content(self, prompt, images, schema):
            import json as codec
            req = codec.loads(prompt.split("\n", 1)[1])
            assert req["arm_order"] == ["left", "right"]
            assert schema["properties"]["steps"]["maximum"] == 50
            assert set(schema["properties"]["arms"]["properties"]) == {"left", "right"}
            assert len(images) == 3
            edit = dict(delta_position=[0.2, 0, 0], delta_rotation_vector=[0, 0, 1], gripper="keep")
            target = dict(position=[0, 0, 0], quaternion_wxyz=[1, 0, 0, 0], gripper_closed=False)
            return dict(
                request_id=req["request_id"], steps=4, reason="left proposal needs a visible correction",
                assessment=dict(
                    task_progress=dict(verified_completed=[], currently_attempting="approach", remaining=["grasp"]),
                    current_subgoal="approach", execution_status="not_started",
                    execution_evidence="no previous execution", expected_next_intent="approach",
                    predicted_next_intent="approach", intent_status="misaligned",
                    intent_evidence="left proposal is offset"),
                arms=dict(
                    left=dict(mode="edit", correct_steps=4, edit=edit, target=target),
                    right=dict(mode="student")),
            )

    control = Coordinator("correct", AdaptiveReview(), tmp_path, 5, "indomain", 1000, FakeArm)
    planner = SimpleNamespace(planner=[0, 1], env_agent=[0, 1])
    selected = control.select(planner, scene(), candidate(), 1, {1: "pick"}, 50, sim_step=0)
    assert selected.shape == (4, 16)
    assert set(control.corrections) == {0}
    assert control.previous["review_mode"] == {"left": "edit", "right": "student"}


@pytest.mark.parametrize("mode", ["student", "edit", "eef"])
@pytest.mark.parametrize("budget", [50, 3])
def test_matched50_releases_chunk_and_only_changes_prefix(tmp_path, mode, budget):
    from r1_gpt6.reviewer import decision_schema, review_prompt

    corrected = budget - 1

    class MatchedReview:
        def review(self, request, images):
            assert request["step_limits"] == dict.fromkeys(("student", "edit", "eef"), budget)
            fields = decision_schema(request)["properties"]
            assert fields["steps"]["minimum"] == fields["steps"]["maximum"] == budget
            assert fields["correct_steps"]["maximum"] == budget
            prompt = review_prompt(request)
            assert '"condition": "sync"' in prompt
            assert '"condition_rules":' in prompt and '"seed":' not in prompt
            response = answer(request)
            response.update(mode=mode, steps=budget, correct_steps=0 if mode == "student" else corrected)
            if mode == "student":
                response["arm_behavior"] = dict.fromkeys(ARMS, "follow")
            return response

    coordinator = Coordinator("correct", MatchedReview(), tmp_path, 5, "sync", 1000,
                              arm_factory=FakeArm, release_policy="matched50")
    planner = SimpleNamespace(planner=[None, None], env_agent=[None, None])
    proposal = candidate()
    selected = coordinator.select(planner, scene(), proposal, 1, {1: {}}, budget)
    assert len(selected) == budget
    for i in range(budget):
        coordinator.resolve_waypoint(i, [np.zeros(7), np.zeros(7)])
    if mode != "student":
        assert not np.array_equal(selected[:corrected], proposal[:corrected])
    suffix = 0 if mode == "student" else corrected
    np.testing.assert_array_equal(selected[suffix:], proposal[suffix:budget])


@pytest.mark.parametrize("stage", ["plan_correct", "plan_only"])
def test_plan_before_each_r1_call_with_phase_rules(tmp_path, monkeypatch, stage):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "third_party/future-robots-eval/RoboFactory"))
    from r1_gpt6 import execution

    events = []
    commands = ["Place the bowl in the drawer.", "Pick up the bowl."]

    class GPT:
        def review_content(self, prompt, images, schema):
            req = json.loads(prompt)
            i = req["step_id"]
            events.append("plan")
            assert len(images) == (3 if i == 0 else 6)
            assert req["condition"] == "indomain"
            assert req["condition_rules"]
            assert req["current_phase"] is None
            assert req["phase_instructions"] == {}
            assert "student_eef_trajectory" not in req
            if i:
                assert req["previous"]["execution"]["waypoints_started"] == 50
            return dict(request_id=req["request_id"], left=commands[i], right="Hold the drawer open.", reason="Retry")

        def review(self, req, images):
            assert stage == "plan_correct"
            events.append("review")
            assert "next_phase" not in decision_schema(req)["properties"]
            assert req["instructions"]["left"] == commands[req["step_id"]]
            result = answer(req)
            del result["next_phase"]
            result.update(steps=50, correct_steps=2)
            return result

    def infer(example):
        assert example["task"] == commands[events.count("infer")] + " | Hold the drawer open."
        events.append("infer")
        return {"actions": candidate()}

    def forbidden(*args):
        pytest.fail("Rule scheduler was invoked")

    class Q(np.ndarray):
        def numpy(self):
            return np.asarray(self)

    obs = {"agent": {arm: {"qpos": np.zeros((1, 9)).view(Q)} for arm in execution.ARMS}}
    env = SimpleNamespace(unwrapped=SimpleNamespace(control_freq=20), get_obs=lambda: obs,
                          step=lambda controls: (obs, 0, False, False, {}), close=lambda: None)
    planner = SimpleNamespace(planner=[None, None], env_agent=[None, None])
    monkeypatch.setattr(execution, "sample_progress", lambda *args: None)
    monkeypatch.setattr(execution, "finalize_episode_metrics", lambda *args, **kwargs: {})
    monkeypatch.setattr(execution, "waypoint_commands", lambda planner, start, target: target[None, :])
    controller = Coordinator(stage, GPT(), tmp_path, 5, "indomain", 1000, FakeArm, release_policy="matched50")
    controller.task = "place_object_bowl_cabinet"
    args = SimpleNamespace(seed=1000, status="", phase_config=None)
    metrics = execution.run_episode(args, env, planner, "test", None, controller, None, {}, scene(),
                                    forbidden, infer, lambda *args: scene(), forbidden, 4000, 52)
    assert metrics["gpt_plans"] == metrics["r1_predictions"] == 2
    if stage == "plan_only":
        assert events == ["plan", "infer"] * 2
        assert metrics["gpt_calls"] == 2 and metrics["gpt_reviews"] == 0
        assert not list(tmp_path.glob("decision_*/review.json"))
        for i, count in enumerate((50, 2)):
            folder = tmp_path / f"decision_{i:04d}"
            np.testing.assert_array_equal(np.load(folder / "selected.npy"), candidate()[:count])
    else:
        assert events == ["plan", "infer", "review"] * 2
        assert metrics["gpt_calls"] == 4 and metrics["gpt_reviews"] == 2


def test_world_frame_bounded_step_tracks_from_measured_joints():
    base = SimpleNamespace(p=np.array([1.0, 0.5, 0]), q=np.array([0.0, 0, 0, 1]))

    class Pin:
        def compute_forward_kinematics(self, q):
            self.q = q

        def get_link_pose(self, index):
            xyzw = Rotation.from_rotvec(self.q[3:6]).as_quat()
            return np.r_[self.q[:3], xyzw[[3, 0, 1, 2]]]

    arm = RobotArm(
        SimpleNamespace(pinocchio_model=Pin(), move_group_link_id=0, joint_limits=[[-3, 3]] * 9),
        SimpleNamespace(
            robot=SimpleNamespace(get_qpos=lambda: np.zeros((1, 9)), pose=base), tcp=SimpleNamespace(pose=base)
        ),
    )
    goal = dict(position=[1.04, 0.5, 0], quaternion_wxyz=base.q)
    joints = arm.bounded_step(goal, np.zeros(7))
    np.testing.assert_allclose(joints[:3], [-0.02 / 1.0025, 0, 0], atol=1e-8)
    # A second update to the same absolute EEF target uses fresh measurements.
    near_goal = np.array([-0.038, 0, 0, 0, 0, 0, 0])
    second = arm.bounded_step(goal, near_goal)
    assert -0.04 < second[0] < -0.0399
    arm.limits[0, 0] = -0.039
    assert arm.bounded_step(goal, near_goal)[0] == -0.039


def test_codex_multimodal_protocol(tmp_path):
    class Rpc:
        def __init__(self, argv, cwd):
            self.events = iter(
                [
                    {"method": "item/started", "params": {"item": {"type": "contextCompaction"}}},
                    {"method": "item/completed", "params": {"item": {"type": "contextCompaction"}}},
                    {"method": "item/completed", "params": {"item": {"type": "agentMessage", "text": "{}"}}},
                    {"method": "turn/completed", "params": {"turn": {"id": "turn", "status": "completed"}}},
                ]
            )

        def request(self, method, params, timeout):
            if method == "thread/start":
                assert params["allowProviderModelFallback"] is False
                return dict(model=MODEL, modelProvider="openai", reasoningEffort=EFFORT, thread=dict(id="thread"))
            if method == "account/read":
                return {"account": {"type": "chatgpt"}}
            if method == "turn/start":
                assert params["input"][-1]["url"].startswith("data:image/png;base64,")
                assert params["outputSchema"] == decision_schema(req)
                return {"turn": {"id": "turn"}}

        def notify(self, *args):
            pass

        def next_message(self, timeout):
            return next(self.events)

        def close(self):
            pass

    req = dict(stage="observe", request_id="id", prefix_cap=5, phases={1: "pick"}, current_phase=1)
    reviewer = CodexReviewer(tmp_path, factory=Rpc)
    assert reviewer.review(req, {"global_image": b"png"}) == {}
    reviewer.close()


def test_api_multimodal_review_and_episode_context(monkeypatch):
    from requests import Response

    monkeypatch.setenv("OPENAI_API_KEY", "test-only-credential")
    req = dict(stage="observe", request_id="r1", prefix_cap=5, phases={1: "pick"}, current_phase=1)
    reviewer = ApiReviewer()
    payloads = []

    def send(prepared, **kwargs):
        assert prepared.url == "https://api.openai.com/v1/responses"
        assert prepared.headers["Authorization"] == "Bearer test-only-credential"
        assert kwargs["allow_redirects"] is False
        payloads.append(json.loads(prepared.body))
        response = Response()
        response.status_code = 200
        message = dict(type="message", role="assistant", content=[dict(type="output_text", text='{"steps":1}')])
        response._content = json.dumps(dict(id="resp_test", status="completed",
                                            output=[dict(type="reasoning"), message])).encode()
        return response

    monkeypatch.setattr(reviewer.session, "send", send)
    for _ in range(2):
        assert reviewer.review(req, {"wrist": b"png"}) == {"steps": 1}
    first, second = payloads
    assert first["model"] == MODEL and first["reasoning"]["effort"] == EFFORT
    assert first["text"]["format"]["schema"] == decision_schema(req)
    assert first["input"][0]["content"][-2:] == [
        {"type": "input_text", "text": "wrist"}, {"type": "input_image", "image_url": "data:image/png;base64,cG5n"}
    ]
    assert "previous_response_id" not in first and second["previous_response_id"] == "resp_test"
    reviewer.close()


def test_api_auth_failures_do_not_expose_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        ApiReviewer()
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-credential")
    reviewer = ApiReviewer()
    error = SimpleNamespace(status_code=401, headers={"x-request-id": "test-id"}, text="invalid test-only-credential")
    monkeypatch.setattr(reviewer.session, "post", lambda *a, **kw: error)
    req = dict(stage="observe", request_id="r1", prefix_cap=5, phases={1: "pick"}, current_phase=1)
    with pytest.raises(RuntimeError, match="HTTP 401") as caught:
        reviewer.review(req, {})
    assert "test-only-credential" not in str(caught.value)
    reviewer.close()


def test_checkpoint_only_deployment_uses_r1_transforms_and_its_own_stats(tmp_path):
    from r1_gpt6.serve import deployment_config
    from openpi.policies.intent_ar_policy import JoinOutputs, PairInputs
    from openpi.training.config_utils import without_augmentation

    folder = tmp_path / "assets" / "paper6_5015188"
    folder.mkdir(parents=True)
    (tmp_path / "params").mkdir()
    fields = {k: [0.0] * 32 for k in ("mean", "std", "q01", "q99")}
    stats = {"actions": fields.copy(), "state": fields.copy()}
    path = folder / "norm_stats.json"
    path.write_text(json.dumps({"norm_stats": stats}), encoding="utf8")
    cfg = without_augmentation(deployment_config(tmp_path))
    assert cfg.name == R1_CONFIG and not cfg.model.communicate and not cfg.model.random_order
    assert cfg.data.assets.asset_id == folder.name
    group = cfg.data.data_transforms(cfg.model)
    assert any(isinstance(t, PairInputs) for t in group.inputs)
    assert any(isinstance(t, JoinOutputs) for t in group.outputs)
    stats["actions"]["q99"] = [1.0] * 16 + [0.0] * 16
    path.write_text(json.dumps({"norm_stats": stats}), encoding="utf8")
    with pytest.raises(ValueError, match="single-arm"):
        deployment_config(tmp_path)
