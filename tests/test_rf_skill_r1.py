"""Offline routing, numerical equivalence and an end-to-end mixed R1 batch."""
import dataclasses

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import gemma, siglip, skill_lora
from openpi.policies.robofactory_policy import RouteAtomicSkill, SKILLS, skill_id
from openpi.training.config import get_config


def test_prompt_contract():
    prompts = (
        "Pick up the meat.", "Place the meat in the pot.", "Hold the meat.", "Move to the camera shutter.",
        "Wait for the other robots.", "Recover.", "Position the hammer above the cube.",
        "Strike the cube with the hammer.", "Press the camera shutter.", "Close the gripper.",
    )
    for index, prompt in enumerate(prompts):
        data = RouteAtomicSkill()({"prompt": np.asarray(prompt)})
        np.testing.assert_array_equal(data["skill_labels"], [index])
    assert skill_id("Pick up the shoe.") == skill_id("Pick up your side of the camera with the gripper open.")
    for bad in ("Lift the meat.", "", "Wait for the other robots. | Recover.", "Pickup"):
        with pytest.raises(ValueError):
            skill_id(bad)


@pytest.mark.parametrize(("eqn", "shape", "tail"), [
    ("BTD,NDH->BTNH", (3, 8, 4), (8,)),
    ("BSD,2KDH->2BSKH", (2, 1, 8, 4), (8,)),
    ("BTNH,NHD->BTD", (3, 4, 8), (3, 4)),
    (None, None, (8,)),
])
def test_gather_matches_composer(eqn, shape, tail):
    def layer(hard):
        cfg = skill_lora.SkillLoRAConfig(num_skills=10, rank=4, alpha=16, per_example=hard)
        if eqn:
            return skill_lora.SkillBankEinsum(shape, skill_lora_config=cfg)
        return skill_lora.SkillBankFeedForward(8, 16, skill_lora_config=cfg)

    x = jax.random.normal(jax.random.key(42), (4, 5, *tail))
    mix = jax.nn.one_hot(jnp.array([[1], [7], [1], [9]]), 10)
    args = (eqn, x) if eqn else (x,)
    fast = layer(True)
    variables = fast.init(jax.random.key(4), *args, mix)
    # Exercise nonzero B factors and repeated IDs.
    params = variables["params"]
    for k, v in params.items():
        if k.endswith("_b_bank"):
            params[k] = jax.random.normal(jax.random.key(5), v.shape) * .03
    dense = layer(False).apply(variables, *args, jnp.repeat(mix, 5, axis=1))
    actual = fast.apply(variables, *args, mix)
    np.testing.assert_allclose(actual, dense, atol=1e-5, rtol=1e-5)
    grads = jax.grad(lambda p: fast.apply({"params": p}, *args, mix).sum())(params)
    for name, grad in grads.items():
        if name.endswith("_bank"):
            assert set(np.flatnonzero(np.any(np.asarray(grad).reshape(10, -1), axis=1))) == {1, 7, 9}


def test_mixed_train_and_inference(monkeypatch):
    cfg = get_config("pi05_robofactory_r1_skill_lora_atomic_v3")
    assert cfg.fsdp_devices == 1 and cfg.batch_size == 32 and len(SKILLS) == 10
    get_gemma, vision = gemma.get_config, siglip.Module

    def small_gemma(name):
        return dataclasses.replace(get_gemma("dummy"), depth=1, lora_configs=get_gemma(name).lora_configs)

    def small_vision(**kwargs):
        return vision(**{**kwargs, "variant": None, "width": 64, "depth": 1, "mlp_dim": 128,
                         "num_heads": 4, "patch_size": (32, 32)})

    monkeypatch.setattr(gemma, "get_config", small_gemma)
    monkeypatch.setattr(gemma, "PALIGEMMA_VOCAB_SIZE", 128)
    monkeypatch.setattr(siglip, "Module", small_vision)
    spec = dataclasses.replace(cfg.model, action_horizon=4, max_token_len=16)
    net = spec.create(jax.random.key(1))
    # A fresh dummy AdaRMS expert has closed residual gates. Open them as in
    # test_pi05_intent_ar so gradients reach the adapters without a checkpoint.
    state = nnx.state(net)
    for path, variable in state.flat_state().items():
        if "Dense_0" in path and path[-1] == "bias" and any(str(s).endswith("_1") for s in path):
            width = variable.value.shape[-1] // 3
            variable.value = variable.value.at[..., 2 * width :].set(1)
    nnx.update(net, state)
    obs = dataclasses.replace(spec.fake_obs(batch_size=2), skill_labels=jnp.array([[0], [8]], dtype=jnp.int32))
    targets = spec.fake_act(batch_size=2)

    @nnx.jit
    def step(model, observation, actions):
        def loss(m):
            return m.compute_loss(jax.random.key(2), observation, actions, train=True).mean()
        return nnx.value_and_grad(loss, argnums=nnx.DiffState(0, cfg.trainable_filter))(model)

    loss, grads = step(net, obs, targets)
    assert np.isfinite(loss)
    banks = [v.value for path, v in grads.flat_state().items() if str(path[-1]).endswith("_b_bank")]
    assert len(banks) == 5
    for grad in banks:
        assert np.isfinite(grad).all()
        assert set(np.flatnonzero(np.any(np.asarray(grad[0]).reshape(10, -1), axis=1))) == {0, 8}
    pred = net.sample_actions(jax.random.key(3), obs, num_steps=2)
    assert pred.shape == (2, 4, 32) and np.isfinite(pred).all()
    with pytest.raises(ValueError, match="one atomic skill"):
        net._action_skills(dataclasses.replace(obs, skill_labels=None))
