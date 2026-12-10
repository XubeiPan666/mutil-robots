"""No-communication R1 with a batch of real single-arm views."""
import dataclasses

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models import model
from openpi.models.pi0_config import Pi0Config
from openpi.shared import array_typing as at
from openpi.models.pi05_intent_ar import Pi05IntentAR, Pi05IntentARConfig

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
    def compute_loss(self, rng, observation, actions, *, train=False):
        image_key, noise_key, time_key = jax.random.split(rng, 3)
        obs = model.preprocess_observation(image_key, observation, train=train, image_keys=VIEWS)
        if actions.shape != (obs.state.shape[0], self.action_horizon, self.action_dim):
            raise ValueError(f"Unexpected single-arm action shape {actions.shape}")
        valid = jnp.arange(self.action_dim) < 8
        target = actions * valid
        noise = jax.random.normal(noise_key, target.shape) * valid
        time = jax.random.beta(time_key, 1.5, 1, (target.shape[0],)) * 0.999 + 0.001
        t = time[:, None, None]
        _, cache, mask = self._condition(obs, None)
        velocity = self._velocity(obs, t * noise + (1 - t) * target, time, cache, mask)
        return jnp.mean(jnp.square((velocity - noise + target)[..., :8]), axis=-1)

    def sample_actions(self, rng, observation, *, num_steps=10, noise=None):
        obs = model.preprocess_observation(None, observation, train=False, image_keys=VIEWS)
        shape = (obs.state.shape[0], self.action_horizon, self.action_dim)
        if noise is None:
            noise = jax.random.normal(rng, shape)
        if noise.shape != shape or (isinstance(num_steps, int) and num_steps < 1):
            raise ValueError("Invalid single-arm noise shape or flow integration length")
        _, cache, mask = self._condition(obs, None)
        return self._sample_arm(obs, noise, cache, mask, num_steps)
