"""Exercise the joint protocol without network or simulator dependencies."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from r1_gpt6.robofactory import hybrid
from r1_gpt6.robofactory.tasks import TASKS


@pytest.mark.parametrize("fixed50", [False, True])
@pytest.mark.parametrize("task", TASKS)
def test_joint_review(task, monkeypatch, tmp_path, fixed50):
    steps = 50 if fixed50 else 1
    names = [f"panda-{i}" for i in range(TASKS[task][0])]
    options = hybrid.choices(task)
    old = {k: options[k][0] for k in names}
    new = {k: options[k][-1] for k in names}
    requests = []

    class Reviewer:
        rpc = SimpleNamespace(total={}, limits={})

        def review_content(self, text, images, schema):
            req = json.loads(text)
            rid = req["request_id"]
            requests.append(req["operation"])
            if req["operation"] == "PLAN":
                return dict(request_id=rid, reason="begin", **old)
            assert req["release_policy"] == ("fixed50" if fixed50 else "adaptive")
            fields = schema["properties"]
            if req["operation"] == "JOINT":
                fields = fields["review"]["anyOf"][1]["properties"]
            assert fields["steps"] == dict(type="integer", minimum=steps, maximum=50)
            if req["operation"] == "JOINT":
                assert req["choices"] == options and req["instructions"] == old
                assert req["previous"]["execution"]["issued_grippers"]
                assert len(schema["properties"]["review"]["anyOf"]) == 2
                if req["step_id"] == 2 and old != new:
                    return dict(request_id=rid, reason="done", review=None, **new)
            status = "progressing" if req["step_id"] else "not_started"
            assessment = dict(task_progress=dict(verified_completed=[], currently_attempting="move", remaining=[]),
                              current_subgoal="move", execution_status=status, execution_evidence="ok",
                              expected_next_intent="move", predicted_next_intent="move",
                              intent_status="aligned", intent_evidence="aligned")
            reply = dict(request_id=rid, steps=steps, reason="ok", assessment=assessment,
                         arms={k: dict(mode="student") for k in names})
            if req["operation"] == "JOINT":
                del reply["request_id"]
                return dict(request_id=rid, reason="continue", review=reply, **old)
            assert req["instructions"] == (new if req["step_id"] else old)
            return reply

    arm = SimpleNamespace(measured=np.eye(4), q=np.zeros(9), preview=lambda rows: rows.tolist())
    monkeypatch.setattr(hybrid, "RobotArm", lambda *_: arm)
    ctrl = hybrid.Hybrid(task, Reviewer(), names, SimpleNamespace(planner=names), names, .05, 4000,
                         joint=True, fixed50=fixed50)
    for i in range(3):
        folder = tmp_path / str(i)
        folder.mkdir()
        assert ctrl.plan(folder, {"sensor_data": {}}, i * steps, i) == list(old.values())
        candidate = np.zeros((50, len(names), 8))
        selected = ctrl.review(candidate)
        if i == 2 and old != new:
            assert selected is None and ctrl.prompts == new
            assert not (folder / "review.json").exists()
            selected = ctrl.review(candidate + 1, after_switch=True)
            assert np.all(selected == 1)
        assert len(selected) == steps
        ctrl.record(selected, dict(issued_grippers=selected[:, :, 7].tolist()))
    count = int(old != new)
    assert requests == ["PLAN", "REVIEW", "JOINT", "JOINT"] + ["REVIEW"] * count
    m = ctrl.metrics(3)
    assert m["calls"] == 4 + count == m["gpt_plans"] + m["gpt_reviews"]
    assert m["skill_switches"] == count and m["executed_reviews"] == 3


def test_reject_unchanged_switch(tmp_path, monkeypatch):
    names = ["panda-0"]
    ctrl = hybrid.Hybrid("StackCube", None, names, SimpleNamespace(planner=names), names, .05, 4000, joint=True)
    ctrl.images = {}
    ctrl.folder = tmp_path
    ctrl.state = dict(step_id=1, remaining_sim_steps=100, arm_order=names)
    ctrl.arms = [SimpleNamespace(preview=lambda rows: rows.tolist())]
    ctrl.prompts = {names[0]: ctrl.options[names[0]][0]}

    def unchanged(text, images, schema):
        rid = schema["properties"]["request_id"]["enum"][0]
        return dict(request_id=rid, reason="again", review=None, **ctrl.prompts)

    monkeypatch.setattr(ctrl, "ask", unchanged)
    with pytest.raises(ValueError, match="Unchanged skills"):
        ctrl.review(np.zeros((50, 1, 8)))
    assert ctrl.retries == 2 and not (tmp_path / "review.json").exists()
