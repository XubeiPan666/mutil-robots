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
    orientation = (dict(orientation="keep") if req.get("release_policy") == "matched50"
                   else dict(quaternion_wxyz=[1, 0, 0, 0]))
    return dict(
        request_id=req["request_id"],
        next_phase=req["current_phase"],
        mode="edit",
        steps=min(2, req["prefix_cap"]),
        reason="The two proposed grasps conflict.",
        arm_behavior={"left": "correct", "right": "hold"},
        edit={k: dict(delta_position=[0.02, 0, 0], delta_rotation_vector=[0, 0, 0], gripper="keep") for k in ARMS},
        target={k: dict(position=[0, 0.02, 0], gripper_closed=True, **orientation) for k in ARMS},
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
        for mutation in (dict(request_id="stale"), dict(next_phase=2), dict(steps=6)):
            with pytest.raises(ValueError):
                apply_decision(review.req, {**review.reply, **mutation}, actions, [FakeArm(), FakeArm()])
        bad = deepcopy(review.reply)
        bad["edit"]["left"]["delta_position"] = [0.06, 0, 0]
        with pytest.raises(ValueError, match="5 cm"):
            apply_decision(review.req, bad, actions, [FakeArm(), FakeArm()])
        bad = deepcopy(review.reply)
        bad["assessment"]["intent_status"] = "aligned"
        with pytest.raises(ValueError, match="Takeover"):
            apply_decision(review.req, bad, actions, [FakeArm(), FakeArm()])


@pytest.mark.parametrize("mode,n,budget,valid", [
    ("student", 15, 100, True), ("edit", 5, 100, True), ("eef", 5, 100, True),
    ("edit", 6, 100, False), ("student", 16, 100, False), ("student", 3, 2, False),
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
        cap = min(15, budget)
        assert f"student 1..{cap}" in limits_text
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
        limit = min(15 if mode == "student" else 5, budget)
        with pytest.raises(ValueError, match=f"mode={mode} steps={n} effective_limit={limit}"):
            select()
    api.close()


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
            assert '"condition":' not in prompt and '"seed":' not in prompt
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


@pytest.mark.parametrize("mode", ["edit", "eef"])
@pytest.mark.parametrize("distance", [0.02, 0.05, 0.10])
def test_matched50_limits_translation_along_requested_direction(tmp_path, mode, distance):
    origin = np.array([0.4, -0.2, 0.3])
    direction = np.array([0.6, 0, -0.8])
    delta = distance * direction
    arm = FakeArm()
    arm.measured[:3, 3] = origin

    class MatchedReview:
        def review(self, request, images):
            self.reply = answer(request)
            self.reply.update(mode=mode, steps=50, correct_steps=2)
            self.reply["arm_behavior"]["right"] = "follow"
            self.reply["edit"]["left"].update(delta_position=delta.tolist(), gripper="closed")
            self.reply["target"]["left"]["position"] = (origin + delta).tolist()
            self.original = deepcopy(self.reply)
            return self.reply

    reviewer = MatchedReview()
    coordinator = Coordinator("correct", reviewer, tmp_path, 5, "sync", 1000,
                              arm_factory=lambda *_: arm, release_policy="matched50")
    planner = SimpleNamespace(planner=[None, None], env_agent=[None, None])
    proposal = candidate()
    selected = coordinator.select(planner, scene(), proposal, 1, {1: {}})
    for i in range(2):
        coordinator.resolve_waypoint(i, [np.zeros(7), np.zeros(7)])
        base = proposal[i, :3] if mode == "edit" else origin
        fraction = (i + 1) / 2 if mode == "edit" else 1
        np.testing.assert_allclose(selected[i, :3], base + fraction * min(distance, 0.05) * direction, atol=1e-12)
        assert selected[i, 7] == -1
    np.testing.assert_array_equal(selected[:, 8:], proposal[:, 8:])
    np.testing.assert_array_equal(selected[2:], proposal[2:])
    folder = tmp_path / "decision_0000"
    assert reviewer.reply == reviewer.original == json.loads((folder / "review.json").read_text())
    audit = folder / "translation_clamps.json"
    if distance > 0.05:
        info = json.loads(audit.read_text())
        assert set(info) == {"left"}
        assert info["left"]["scale"] == pytest.approx(0.05 / distance)
        expected = 0.05 * direction if mode == "edit" else origin + 0.05 * direction
        np.testing.assert_allclose(info["left"]["limited"], expected)
    else:
        assert not audit.exists()


@pytest.mark.parametrize("mode", ["edit", "eef"])
@pytest.mark.parametrize("case", ["rotation", "legacy"])
def test_translation_scaling_preserves_other_checks(tmp_path, mode, case):
    class InvalidReview:
        def review(self, request, images):
            reply = answer(request)
            reply.update(mode=mode, steps=2, correct_steps=2)
            reply["edit"]["left"]["delta_position"] = [0.1, 0, 0]
            reply["target"]["left"]["position"] = [0.1, 0, 0]
            if case == "rotation":
                reply["edit"]["left"]["delta_rotation_vector"] = [0.36, 0, 0]
                reply["target"]["left"]["orientation"] = {"delta_rotation_vector": [0.36, 0, 0]}
            return reply

    coordinator = Coordinator("correct", InvalidReview(), tmp_path, 5, "sync", 1000,
                              arm_factory=FakeArm, release_policy=None if case == "legacy" else "matched50")
    planner = SimpleNamespace(planner=[None, None], env_agent=[None, None])
    with pytest.raises(ValueError, match="0.35 rad" if case == "rotation" else "5 cm"):
        coordinator.select(planner, scene(), candidate(), 1, {1: {}}, remaining=2)
    assert (tmp_path / "decision_0000" / "translation_clamps.json").exists() == (case == "rotation")


@pytest.mark.parametrize("mode", ["edit", "eef"])
@pytest.mark.parametrize("value", [[float("inf"), 0, 0], [[0.1, 0, 0]]])
def test_matched50_rejects_invalid_translation(mode, value):
    req = dict(stage="correct", release_policy="matched50", request_id="test", step_id=0,
               current_phase=1, phases={1: {}}, prefix_cap=50, remaining_waypoints=50,
               current_eef={"left": {"position": [0, 0, 0]}}, student_eef_trajectory={"left": []})
    reply = answer(req)
    reply.update(mode=mode, steps=50, correct_steps=2)
    reply["edit"]["left"]["delta_position"] = value
    reply["target"]["left"]["position"] = value
    with pytest.raises(ValueError, match="Finite 3D"):
        apply_decision(req, reply, candidate(), [FakeArm(), FakeArm()])


def test_matched50_eef_keeps_or_rotates_each_measured_orientation_once(tmp_path):
    from r1_gpt6.reviewer import review_prompt

    arms = [FakeArm(), FakeArm()]
    arms[0].measured[:3, :3] = Rotation.from_euler("x", 179, degrees=True).as_matrix()
    arms[1].measured[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    delta = [0.0, 0.0, 0.35]

    class RelativeReview:
        def review(self, request, images):
            schema = decision_schema(request)["properties"]["target"]["properties"]
            for arm in ARMS:
                assert set(schema[arm]["required"]) == {"position", "gripper_closed", "orientation"}
                assert "quaternion_wxyz" not in schema[arm]["properties"]
            assert "world axes" in review_prompt(request)
            self.reply = answer(request)
            self.reply.update(mode="eef", steps=50, correct_steps=3, arm_behavior=dict.fromkeys(ARMS, "correct"))
            self.reply["target"]["right"]["orientation"] = {"delta_rotation_vector": delta}
            return self.reply

    reviewer = RelativeReview()
    co = Coordinator("correct", reviewer, tmp_path, 5, "sync", 1000,
                     arm_factory=lambda i, _: arms[i], release_policy="matched50")
    planner = SimpleNamespace(planner=[0, 1], env_agent=[None, None])
    co.select(planner, scene(), candidate(), 1, {1: {}})
    for i, arm in enumerate(arms):
        expected = arm.measured[:3, :3]
        if i == 1:
            expected = Rotation.from_rotvec(delta).as_matrix() @ expected
        goals = co.corrections[i][1]
        assert len(goals) == 3
        for goal in goals:
            q = np.asarray(goal["quaternion_wxyz"])
            np.testing.assert_allclose(Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix(), expected, atol=1e-12)
    assert reviewer.reply["target"]["left"]["orientation"] == "keep"
    assert reviewer.reply["target"]["right"]["orientation"] == {"delta_rotation_vector": delta}


@pytest.mark.parametrize("orientation", [
    "absolute", None, {"delta_rotation_vector": [0.3, 0.3, 0]},
    {"delta_rotation_vector": [0, 0, 2 * np.pi]}, {"delta_rotation_vector": [0, 0, float("nan")]},
    {"delta_rotation_vector": [0, False, 0]}, {"delta_rotation_vector": [0, 0]},
])
def test_matched50_rejects_invalid_eef_orientation(orientation):
    from r1_gpt6.controller import _resolve_eef_orientation

    target = dict(position=[0, 0, 0], gripper_closed=True, orientation=orientation)
    with pytest.raises(ValueError):
        _resolve_eef_orientation(target, {"quaternion_wxyz": [1, 0, 0, 0]})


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


@pytest.mark.parametrize("matched", [False, True])
def test_codex_multimodal_protocol(tmp_path, matched):
    class Rpc:
        def __init__(self, argv, cwd):
            self.events = iter(
                [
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
                assert ("target.orientation" in params["input"][0]["text"]) == matched
                return {"turn": {"id": "turn"}}

        def notify(self, *args):
            pass

        def next_message(self, timeout):
            return next(self.events)

        def close(self):
            pass

    req = dict(stage="observe", request_id="id", prefix_cap=5, phases={1: "pick"}, current_phase=1)
    if matched:
        req.update(stage="correct", release_policy="matched50", prefix_cap=50)
    reviewer = CodexReviewer(tmp_path, factory=Rpc)
    assert reviewer.review(req, {"global_image": b"png"}) == {}
    reviewer.close()


@pytest.mark.parametrize("matched", [False, True])
def test_api_multimodal_review_and_episode_context(monkeypatch, matched):
    from requests import Response

    monkeypatch.setenv("OPENAI_API_KEY", "test-only-credential")
    req = dict(stage="observe", request_id="r1", prefix_cap=5, phases={1: "pick"}, current_phase=1)
    if matched:
        req.update(stage="correct", release_policy="matched50", prefix_cap=50)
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
    assert ("target.orientation" in first["input"][0]["content"][0]["text"]) == matched
    fields = first["text"]["format"]["schema"]["properties"]["target"]["properties"]["left"]["properties"]
    assert ("quaternion_wxyz" in fields) == (not matched)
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
