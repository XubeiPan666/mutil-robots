# RoboFactory J1 / J2

Both modes require tool_call, SD on and JAR on. Without --review-context the original
joint and blind controllers remain available. J1 uses independent and J2 uses
joint_context. Review output is always limited to one delegated arm when at least
two arms are delegated. Both modes schedule a common prefix and the actions of
unassigned arms without seeing proposals. No delegation uses Direct. A singleton
uses the original TOOL_REVIEW schema. Private review sessions receive the previous
execution, compact executed history and previous/current images. The coordinator
receives no candidate arrays or private review text.

## Offline tests

Run from the repository with its Python dependencies installed.

```bash
python -m pytest -q tests/test_rf_review_context.py tests/test_rf_tool.py tests/test_rf_blind.py tests/test_rf11_recovery.py
```

## Preparing matched batches on amax

Use the original R1-V2 step 29999, 50-step inference and a separate idle device for
the R1 server. Run the simulator from the upstream RoboFactory checkout with this
repository first on PYTHONPATH. Set CODEX_HOME=/data6/pxb/codex-homes/suger,
unset OPENAI_API_KEY and CODEX_API_KEY, set RF_CODEX_RECOVERY=1, R1_GPT_MODEL=gpt-6.2-sol,
R1_GPT_EFFORT=high and RF_R1_CONFIG=pi05_robofactory_r1_atomic_v2. Use the same
service tier for both groups and bypass proxies for localhost. Only the dedicated
suger launcher is used in these modes.

Given an output root, local R1 port and two free 3090 UUIDs, print both commands.
The generator does not start a worker. Each command schedules one worker per UUID.

```bash
python "$REPO/scripts/robofactory/review_context_cases.py" "$ROOT" --port "$PORT" --gpus "$GPU_A" "$GPU_B" --count 5
```

The first five seeds give 15 episodes per group. Use count 20 under the same root
only if the protocol stays fixed. Finished metrics are skipped. Preserve unscored
attempts and inspect any exceptions before retrying their original seeds.

```bash
for mode in independent joint_context; do
  python -m r1_gpt6.robofactory.report "$ROOT/tool_call/$mode/acg_wrist/steps_4000/320x240/live" --live-root --seed 1000 --episodes 5 --tasks LiftBarrier CameraAlignment TakePhoto
done
```

Each decision folder stores per-arm request and reply JSON, the episode directory
contains decisions.jsonl, and metrics.json is written only on normal completion.
For exposure report both multi-candidate rounds and episodes with at least one
such round. Compute mixed Keep/change among multi-candidate rounds, excluding
nondelegated arms. Compare all matched seeds, including those without exposure.
Actual calls can differ through retries and subsequent closed-loop decisions.
