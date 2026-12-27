"""No-communication R1 with a batch of real single-arm views."""
import dataclasses

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models import model
from openpi.models import skill_lora
from openpi.models.pi0_config import Pi0Config
from openpi.shared import array_typing as at
from openpi.models.pi05_intent_ar import Pi05IntentAR, Pi05IntentARConfig
from openpi.policies.robofactory_policy import SKILLS

VIEWS = ("base_0_rgb", "left_wrist_0_rgb")


@dataclasses.dataclass(frozen=True)
class RoboFactoryR1Config(Pi05IntentARConfig):
    communicate: bool = False
    random_order: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.communicate or self.random_order:
            raise ValueError("Independent arm sampling requires no-communication R1")

    def create(self, rng):
        return RoboFactoryR1(self, rngs=nnx.Rngs(rng))

    def inputs_spec(self, *, batch_size=1):
        obs, actions = Pi0Config.inputs_spec(self, batch_size=batch_size)
        with at.disable_typechecking():
            obs = dataclasses.replace(obs, images={k: obs.images[k] for k in VIEWS},
                                      image_masks={k: obs.image_masks[k] for k in VIEWS})
        return obs, actions


class RoboFactoryR1(Pi05IntentAR):
    physical_dim = 8

    def compute_loss(self, rng, observation, actions, *, train=False):
        image_key, noise_key, time_key = jax.random.split(rng, 3)
        obs = model.preprocess_observation(image_key, observation, train=train, image_keys=VIEWS)
        if actions.shape != (obs.state.shape[0], self.action_horizon, self.action_dim):
            raise ValueError(f"Unexpected single-arm action shape {actions.shape}")
        valid = jnp.arange(self.action_dim) < self.physical_dim
        target = jnp.where(valid, actions, 0)
        if obs.action_mask is not None:
            # A future masked target must not influence earlier tokens through attention.
            target = jnp.where(obs.action_mask[..., None], target, 0)
        noise = jax.random.normal(noise_key, target.shape) * valid
        time = jax.random.beta(time_key, 1.5, 1, (target.shape[0],)) * 0.999 + 0.001
        t = time[:, None, None]
        _, cache, mask = self._condition(obs, None)
        velocity = self._velocity(obs, t * noise + (1 - t) * target, time, cache, mask)
        loss = jnp.mean(jnp.square((velocity - noise + target)[..., :self.physical_dim]), axis=-1)
        if obs.action_mask is None:
            return loss
        # train.py takes the mean over B,H. Give each valid starting sample equal weight.
        count = jnp.sum(obs.action_mask, axis=-1, keepdims=True)
        return jnp.where(obs.action_mask, loss, 0) * (self.action_horizon / jnp.maximum(count, 1))

    def sample_actions(self, rng, observation, *, num_steps=10, noise=None):
        obs = model.preprocess_observation(None, observation, train=False, image_keys=VIEWS)
        shape = (obs.state.shape[0], self.action_horizon, self.action_dim)
        if noise is None:
            noise = jax.random.normal(rng, shape)
        if noise.shape != shape or (isinstance(num_steps, int) and num_steps < 1):
            raise ValueError("Invalid single-arm noise shape or flow integration length")
        _, cache, mask = self._condition(obs, None)
        return self._sample_arm(obs, noise, cache, mask, num_steps, physical_dim=self.physical_dim)


@dataclasses.dataclass(frozen=True)
class RoboFactorySkillR1Config(RoboFactoryR1Config):
    """Same R1 prefix, flow target and sampling. Only the action expert adapters differ."""

    paligemma_variant: str = "gemma_2b_lora"
    action_expert_variant: str = "gemma_300m_lora"
    skill_lora_rank: int = 4
    skill_lora_alpha: float = 16.0

    def __post_init__(self):
        super().__post_init__()
        if self.skill_lora_rank < 1 or self.skill_lora_alpha <= 0:
            raise ValueError("Skill LoRA rank and alpha must be positive")
        if self.action_expert_variant not in ("gemma_300m_lora", "dummy"):
            raise ValueError("Use the LoRA expert variant to freeze its base weights")

    def create(self, rng):
        return RoboFactorySkillR1(self, rngs=nnx.Rngs(rng))

    def inputs_spec(self, *, batch_size=1):
        obs, actions = super().inputs_spec(batch_size=batch_size)
        with at.disable_typechecking():
            obs = dataclasses.replace(obs, skill_labels=jax.ShapeDtypeStruct((batch_size, 1), jnp.int32))
        return obs, actions


class RoboFactorySkillR1(RoboFactoryR1):
    @staticmethod
    def _action_expert_config(config):
        base = RoboFactoryR1._action_expert_config(config)
        bank = skill_lora.SkillLoRAConfig(
            num_skills=len(SKILLS), rank=config.skill_lora_rank, alpha=config.skill_lora_alpha, per_example=True
        )
        return dataclasses.replace(base, lora_configs={}, skill_lora_configs={"attn": bank, "ffn": bank})

    def _action_skills(self, obs):
        if obs.skill_labels is None or obs.skill_labels.shape != (obs.state.shape[0], 1):
            raise ValueError("Expected one atomic skill ID per R1 sample")
        return [None, jax.nn.one_hot(obs.skill_labels, len(SKILLS))]
