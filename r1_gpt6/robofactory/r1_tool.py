"""Expose the requested subset of one simultaneous observation to the local R1 service."""
import numpy as np

from .r1 import frames, infer


def predict_robot_action(session, args, obs, state, index, names, arms, skills):
    indices = [i for i, name in enumerate(names) if name in skills]
    if not indices or len(indices) != len(skills):
        raise ValueError("Invalid R1 subset")
    prompts = [skills[names[i]] for i in indices]
    actions, checkpoint = infer(session, args, state, frames(obs, len(names)), prompts, index,
                                arm_indices=indices)
    preview = {}
    if getattr(args, "jar", "on") == "on":
        preview = {names[i]: arms[i].preview(actions[:, j]) for j, i in enumerate(indices)}
    # Unrequested slots are never previewed. adaptive.select requires timed GPT targets
    # for all their ticks, and Hybrid.resolve replaces all seven joints before step().
    chunk = np.zeros((50, len(names), 8), dtype=actions.dtype)
    chunk[:, indices] = actions
    return chunk, preview, checkpoint
