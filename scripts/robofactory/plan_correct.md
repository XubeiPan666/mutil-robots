# RoboFactory GPT planning and R1 review

## GPT with optional R1 proposals

Use `R1_CONTROLLER=tool_call` with `scripts/robofactory/eval_r1.sh`. The script
defaults this controller to medium effort. Set `R1_GPT_EFFORT=low` for the
paired comparison. Use a separate results directory for each setting. An R1
server must be available even if GPT chooses direct control for a whole episode.

At each observation GPT returns an ACT decision with a rationale and an
assessment of the previous execution. It receives the same technique guidance
as the adaptive controller and the available atomic skills per arm. It sees
only sensor images, measured robot state, task information and execution history.

* `direct` supplies 1–50 synchronized Cartesian waypoints. The pure GPT
  interpolator can spend multiple control ticks on each waypoint.
* `call_r1` selects one listed skill for each requested arm and null elsewhere.
  One local batch produces 50 candidates per selected arm. With the simulation
  paused, TOOL_REVIEW must approve, edit, retarget or replace these candidates.
  All other arms receive timed GPT trajectories, including any holds. The
  entire group executes 1–50 shared control ticks. A malformed review may be
  corrected twice without repeating R1 inference or advancing the scene.

Run the report with `--live-root --episodes 2` on the corresponding
`tool_call/acg_wrist/steps_2500/320x240/live` directory. `tool_calls` counts
batches and `r1_predictions` counts requested arms. `proposal_modes` excludes
arms with no candidate. `direct_points` counts started waypoints, including
an interrupted final waypoint. `direct_ticks` and `tool_ticks` count actual
environment steps. For a tool call after a GPT-reported direct failure,
`recovery_outcomes` records GPT's next assessment or the terminal episode
outcome if no new observation follows. Only the simulator scores task success.
The decision directory holds the ACT exchange, optional tool and review
exchange, and actual execution. Candidate arrays follow the ordered arm
names in `tool.json`. Executed arrays always include all arms.

## Adaptive review

Set `R1_CONTROLLER=adaptive` to retain PLAN and the 50-point R1 preview while
letting REVIEW choose 1–50 shared control ticks within the remaining budget.
Each arm may follow R1, edit its prefix, track one EEF target, or generate
a timed sequence of absolute TCP targets with independent gripper commands.
Generated targets use the same bounded joint update as EEF, one per tick.
Each inclusive `until_step` ends a target interval. The last equals `steps`.
The execution log records per-arm modes, requested and actual ticks.
This variant supplies task-specific guidance based on the public demonstration
scripts and seeds Python, NumPy and Torch before scene construction.

```bash
export R1_CONTROLLER=adaptive SEED=1000 EPISODES=5 RF_ACG_WRIST=1 RF_MAX_SIM_STEPS=4000
export RF_WORKERS_PER_GPU=1 RF_RESULTS="$PROJECT_WS/eval_runs/rf_adaptive"
mkdir -p "$RF_RESULTS"
bash scripts/robofactory/eval_r1.sh "$RF_RESULTS/session_$(date +%s)" "$POLICY_UUIDS" "${SIM_UUIDS[@]}"
variant="$RF_RESULTS/adaptive/acg_wrist/steps_4000"
python3 -m r1_gpt6.robofactory.report "$variant/320x240/live" --live-root --episodes 5 --seed 1000
```

Create `$variant/stop` to stop scheduling new episodes. Multiple simulator
workers can share a GPU by setting RF_WORKERS_PER_GPU above one.

## Joint semantic review

Use the adaptive launch above with a fresh results directory and these settings
for the 22-episode comparison. Clear RF_CASES to use both seeds for all tasks.

```bash
unset RF_CASES
export R1_CONTROLLER=joint_semantic SEED=1000 EPISODES=2 RF_ACG_WRIST=1 RF_MAX_SIM_STEPS=2500
export R1_GPT_MODEL=gpt-6.2-sol R1_GPT_EFFORT=high R1_PREFIX=50
bash scripts/robofactory/eval_r1.sh "$RF_RESULTS/session_$(date +%s)" "$POLICY_UUIDS" "${SIM_UUIDS[@]}"
variant="$RF_RESULTS/joint_semantic/acg_wrist/steps_2500"
python3 -m r1_gpt6.robofactory.report "$variant/320x240/live" --live-root --episodes 2 --seed 1000
```

The first proposal and any replacement after a skill switch require review.
Each reviewed arm sets precision and a deadline in extra autonomous ticks after
the approved action. A zero deadline requires immediate review at the next
observation. Each subsequent proposal uses three R1 draws. The mean pairwise TCP
distance in mm is doubled for high precision. All arms advance together up to
the first over-threshold tick (excluded), earliest deadline or simulation limit.
The chosen joint draw minimizes summed TCP distance to all draws over the released
prefix or over the available proposal for review.

The episode starts at lambda 18. After each execution, add
`0.5 * (GPT replies - 0.02 * actual ticks)` and clip to [0, 30].
The target is a soft budget. Calls include planning, skill switches and validation
replies. The gate log contains per-tick risks and previous deadlines. The execution
log contains actual steps, lambda changes and updated deadlines. Only autonomous
execution spends the new authorization.

## Fixed 50-step review

Run the 11 original RoboFactory tasks with the atomic_v2 R1 checkpoint. The public goal,
fixed training views (320x240), robot measurements, last execution and per-arm instruction
vocabulary go to the planner. The vocabulary is drawn from atomic_plan.json without its
phase order or durations. The planner may choose each arm independently. No simulator
object state or scoring signals are passed to the planner or reviewer.

One Codex conversation per episode alternates PLAN and REVIEW. Every review gets all
50 predicted TCP poses per arm. The student/edit/eef gate and per-arm follow/hold/correct
choices match the ACG plan_correct experiment. RoboFactory uses one joint target per
control tick. The environment can end a chunk early on success, termination or timeout.
The per-task limits come from RoboFactory registration. A rejected response gets at most
two retries on the unchanged observation. Errors do not count as scored episodes.

On amax, authenticate Codex with ChatGPT and set the GPU UUID lists in your shell.
Use a new absolute session directory on every invocation, and reuse the same absolute
results directory only when resuming identical settings.

```bash
export R1_GPT_MODEL=gpt-6.2-sol R1_GPT_EFFORT=high R1_CONTROLLER=plan_correct R1_PREFIX=50
export SEED=1000 EPISODES=30 RF_RETRIES=2 RF_RESULTS="$PROJECT_WS/eval_runs/rf_plan_correct"
bash scripts/robofactory/eval_r1.sh "$RF_RESULTS/session_$(date +%s)" "$POLICY_UUIDS" "${SIM_UUIDS[@]}"
python3 -m r1_gpt6.robofactory.report "$RF_RESULTS" --episodes 30 --seed 1000
```

POLICY_UUIDS is a comma-separated string. SIM_UUIDS is a Bash array with one UUID per
3090. Create `$RF_RESULTS/plan_correct/stop` to stop taking new episodes. Inspect the
reason before moving that file aside to resume. Each launch skips all previously scored
task/seed pairs including timeouts. The report uses environment success, and lists the
number scored separately from successes.

For the wrist-camera run, set `RF_ACG_WRIST=1 RF_MAX_SIM_STEPS=4000` in the
environment of eval_r1.sh. Both PLAN and REVIEW receive the fixed views and a
320x240 TCP view per arm. R1 keeps the original training views. The simulator
and both GPT requests use the same control-step limit. For this combination
the stop file and 1000 seed report are under the following paths.

```bash
variant="$RF_RESULTS/plan_correct/acg_wrist/steps_4000"
python3 -m r1_gpt6.robofactory.report "$variant/320x240/live/1000"
# To pause after active episodes finish, create "$variant/stop".
```
