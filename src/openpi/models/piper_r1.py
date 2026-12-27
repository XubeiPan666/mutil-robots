"""Shared no-communication R1 with a six-joint Piper arm and one gripper."""

import dataclasses

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models.robofactory_r1 import RoboFactoryR1
from openpi.models.robofactory_r1 import RoboFactoryR1Config
from openpi.shared import array_typing as at


@dataclasses.dataclass(frozen=True)
class PiperR1Config(RoboFactoryR1Config):
    paligemma_variant: str = "gemma_2b_lora"
    action_expert_variant: str = "gemma_300m_lora"

    def create(self, rng):
        return PiperR1(self, rngs=nnx.Rngs(rng))

    def inputs_spec(self, *, batch_size=1):
        obs, actions = super().inputs_spec(batch_size=batch_size)
        with at.disable_typechecking():
            mask = jax.ShapeDtypeStruct((batch_size, self.action_horizon), jnp.bool_)
            return dataclasses.replace(obs, action_mask=mask), actions


class PiperR1(RoboFactoryR1):
    physical_dim = 7

    def compute_loss(self, rng, observation, actions, *, train=False):
        if observation.action_mask is None or observation.action_mask.shape != actions.shape[:2]:
            raise ValueError("Piper requires a per-sample, per-step atomic action mask")
        return super().compute_loss(rng, observation, actions, train=train)
