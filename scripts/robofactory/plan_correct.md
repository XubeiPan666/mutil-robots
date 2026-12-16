# RoboFactory GPT planning and R1 review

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
