# Piper atomic_v2 R1

Set PROJECT_WS to the project workspace containing datasets/piper_realworld_3tasks
and assets. Run from the checkout root with the OpenPI environment active and
the checkout's src, packages/openpi-client/src and root first in PYTHONPATH.

```bash
python -m scripts.piper.prepare_norm
python -m scripts.piper.check_r1
```

The configuration is `pi05_piper_r1_atomic_v2`. It initializes from the Pi0.5
base parameters (FUTURE_PI05_PARAMS) with R1 LoRA adapters. The probe only
initializes the training state and differentiates a three-example batch. It
never calls the optimizer, saves a checkpoint or starts a W&B run.

Each example uses one arm's instruction and joints, the top camera and that
arm's wrist camera in the shared private slot. The first six targets are
deltas relative to the initial joints. The seventh is absolute gripper command.
The norm asset `piper_atomic_v2_delta6_h50` includes only supervised training
starts and their valid action targets. Regenerate it when annotations change.

The index is taken from atomic_v2/frames.npz and checked against splits.json.
Only the training split is selected by default. The action mask stops at the
first masked frame, change of instruction for that arm or end of episode.
Each sample receives equal loss weight regardless of the valid prefix length.
The three probe coordinates (episode, frame, arm) refer to this data revision
and include one partial chunk per task.
