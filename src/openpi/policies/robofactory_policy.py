import dataclasses

import numpy as np


# Checkpoint contract: never reorder. One ID per verb, shared across objects and arms.
SKILLS = ("Pick up", "Place", "Hold", "Move", "Wait", "Recover", "Position", "Strike", "Press", "Close")


def skill_id(prompt: str) -> int:
    text = " ".join(prompt.strip().removesuffix(".").casefold().split())
    if "|" not in text:
        for index, skill in enumerate(SKILLS):
            prefix = skill.casefold()
            if text == prefix or text.startswith(prefix + " "):
                return index
    raise ValueError(f"Unknown single-arm RoboFactory skill: {prompt!r}")


@dataclasses.dataclass(frozen=True)
class RouteAtomicSkill:
    """Run before tokenization, for both dataset samples and policy.infer()."""

    def __call__(self, data):
        prompt = data["prompt"]
        if not isinstance(prompt, str):
            prompt = prompt.item()
        return {**data, "skill_labels": np.array([skill_id(prompt)], dtype=np.int32)}


@dataclasses.dataclass(frozen=True)
class SingleArmOutputs:
    physical_dim: int = 8

    def __call__(self, data):
        return {**data, "actions": data["actions"][..., :self.physical_dim]}
