# R1 与 GPT-6 的双臂协作实验

本分支在叠方块仿真中研究一个问题：两只机械臂各自按同一份 R1 策略生成动作后，让 GPT 同时审查两个候选，能否提高组合动作的成功率？训练沿用现有 R1，研究变量在闭环推理阶段。当前入口支持原始顺序、反序、同步、同步反序四种 clean 条件，每次启动运行一个条件、一个种子。

## 一次决策怎样发生

1. 仿真在同一时刻取全局相机和两路腕相机、每只臂的关节和夹爪状态，以及当前阶段的双臂指令。R1 服务接收一份成对的请求。R1 共享单臂参数，分别处理各臂私有输入，可以看全局图，臂间通信关闭。
2. R1 的模型内部生成关节增量。策略输出变换完成反归一化和关节绝对值恢复，HTTP 客户端收到 50 × 16 的绝对目标。前八维属于 panda-0，后八维属于 panda-1，各为七个关节和一个夹爪命令。夹爪正值张开、负值闭合。相同种子和提案序号生成相同的 R1 初始噪声，便于配对比较。
3. 审查器接收当前三张 RGB、上一决策的 RGB 与执行记录、实测机器人状态、阶段指令、同一世界坐标系中的两条 TCP 轨迹和夹爪序列。轨迹由机器人的前向运动学计算，无需模拟物体的未来。GPT 消息中的 left 和 right 固定指 panda-0 和 panda-1。
4. GPT 分别判断上次执行结果和下次动作意图，明确两只臂是跟随候选、保持原位，还是接受修正。接受修正要求有失败或意图不匹配的证据。相对位移上限为 5 cm，旋转上限为 0.35 rad。edit 和 eef 在每个策略动作前读取实测关节，按 RoboDojo 的阻尼雅可比算法向当前末端目标迈一步（平移最多 2 cm、旋转最多 0.1 rad、各关节变化最多 0.05 rad，并遵守关节限位）。每步经 RoboFactory 的 TOPP 与双臂同步控制执行，随后重新读取关节。纠正轮的 selected.npy 保存已开始执行的策略目标。该接口服务 RoboFactory 仿真实验。
5. 执行完前缀后重新观察并重新提案。C 选定的阶段作用于下一次 R1 请求。指标来自仿真和官方里程碑跟踪器。无效审查、无可用关节指令、超时或服务错误写入 error.json，并以异常结束，以便统计基础设施错误与策略任务失败。

| 模式 | GPT 的作用 | 每次执行的 R1 目标点数 |
| --- | --- | --- |
| baseline | 无，完整 R1 对照 | 50 |
| observe（A） | 记录判断和建议，执行原始 R1 | 50 |
| prefix | 无，检验缩短前缀本身的影响 | 默认 5 |
| correct（B） | 沿用官方阶段，选择 student、edit 或 eef | student 1–15，edit/eef 1–5，由 GPT 选择 |
| plan_only | 碗入柜对照组。GPT 只给两臂下指令，R1 直接执行，每轮不做动作审查 | matched50 |
| plan_correct | 仅用于 place_object_bowl_cabinet。每轮 GPT 先选两条原子指令，R1 预测后 GPT 再审查。首轮也跳过规则调度 | 支持 matched50 |
| schedule（C） | 在 B 上增加下一阶段选择，范围限定为该条件 YAML 的阶段 | 同 B |

GPT 每轮接收双臂各 50 个目标点的末端轨迹，剩余策略动作预算会收紧各模式允许的执行条数。`--prefix` 只控制纯 R1 的 prefix 对照。各组默认使用 `--max-sim-steps 4000`，每次 env.step() 消耗一个控制步。默认策略目标点预算与控制步上限相同，每个已执行的目标点至少需要一个控制步。单独设小 `--max-waypoints` 可以提前结束回合。metrics.json 的 sim_steps、policy_waypoints、r1_predictions 和 end_reason 分别记录实际控制步、已开始执行的目标点、模型预测次数和结束原因。比较时应在相同新预算下重跑基线和纠正组，历史 600 步结果单列。

## 本地运行

从本分支根目录启动两个进程。模型进程使用训练环境；仿真进程使用该版本 RoboFactory 的独立环境。仿真资产需要位于本分支内嵌评测树使用的位置，配置步骤见 [RoboFactory 安装说明](../third_party/future-robots-eval/docs/installation.md)。真实运行需要自行提供训练出的 R1 检查点，保留其 params 和包含单臂归一化统计的 assets 子目录。可复用 OpenPI 已有的分词器缓存。

**模型进程**。将路径替换为 R1 检查点的实际 step 目录。下例使用 PowerShell。

```powershell
$env:R1_CHECKPOINT = 'D:\checkpoints\pi05_intent_ar_r1_no_comm_fixed_order\experiment\29999'
uv run --frozen --with flask python -m r1_gpt6.serve --checkpoint-dir "$env:R1_CHECKPOINT" --port 20011
```

服务在本机回环端口监听。它直接读取检查点内的统计量，保留 R1 的训练输入和动作输出变换。健康检查显示所选配置和检查点路径；外部复制的权重由实验者核对来源，参数形状本身无法证明训练时使用了哪个消融配置。

**仿真进程**。在独立评测环境中回到本分支根目录，用同一种子先运行 R1 对照，再运行 A 或 B。每次选一个新的输出目录。

```powershell
python -m r1_gpt6.rollout --stage baseline --condition indomain --seed 1000 --output r1_gpt6_runs/r1_baseline_1000
python -m r1_gpt6.rollout --stage observe --condition indomain --seed 1000 --output r1_gpt6_runs/r1_observe_1000
python -m r1_gpt6.rollout --stage correct --condition indomain --seed 1000 --output r1_gpt6_runs/r1_correct_1000
```

条件名为 `indomain`、`reorder`、`sync`、`syncreorder`。官方 clean 脚本在每个条件使用种子 1000 至 1099。B 和 C 的模型、检查点、种子、前缀上限与目标点预算应保持一致。B/C 遇到局部 IK 拒绝会保留现场，统计结果时请同时列出错误局数。

**选择审查方式**。observe、correct、schedule 可以通过 `--reviewer` 选择 GPT 的调用方式。两种方式都发送相同的仿真 RGB、机器人状态、候选轨迹和指令，使用相同的决策格式。新基准默认使用 `gpt-6.2-sol / high`，每局的 `run.json` 记录实际模型、推理强度和调用方式。复跑历史对照时，在启动评测前设置 `R1_GPT_MODEL=gpt-6-astra` 和 `R1_GPT_EFFORT=xhigh`。baseline 和 prefix 只运行 R1。

- `--reviewer codex` 为默认值。在仿真机启动 `codex app-server`，使用已登录的 ChatGPT 账号及其 Codex 用量。
- `--reviewer api` 由仿真进程直接请求 OpenAI Responses API，使用环境变量 `OPENAI_API_KEY`。计算节点需要能访问 `api.openai.com`，API 项目需要有模型权限和可用额度。每局使用存储的响应 ID 延续审查上下文。服务错误会中止该局，便于单独统计。

在独占 Linux 账号的提交终端输入密钥，再用已有的 `sbatch --export=ALL` 提交评测脚本。密钥输入时不回显。共享同一 Linux 用户的进程缺少凭据隔离。

```bash
read -rsp 'OpenAI API Key: ' OPENAI_API_KEY
echo
export OPENAI_API_KEY
```

在作业脚本中，R1 服务就绪后，可以这样运行一次 API 审查（`PORT` 和 `RUN` 由作业脚本设置）：

```bash
python -m r1_gpt6.rollout --stage observe --reviewer api --condition indomain \
  --seed 1000 --port "$PORT" --output "$RUN/episode"
```

提交后可在登录终端执行 `unset OPENAI_API_KEY`。作业使用提交时导出的值。[Responses API 文档](https://developers.openai.com/api/reference/resources/responses/methods/create)

## 结果与本地验证

每局的 run.json 记录检查点、条件、种子和控制设置；metrics.json 记录任务成功、各里程碑与进度，video 存放仿真录像。A/B/C 的 decision 目录保存原始相机图、审查输入、GPT 判断、原始 R1 提案、选中的动作及实际执行步数。可直接逐局检查“GPT 建议改变了什么”和“仿真最终发生了什么”。

在已有训练测试依赖的 Python 环境可执行：

```shell
uv run --frozen --with flask python -m pytest -q tests/test_r1_gpt6.py tests/test_r1_gpt6_rollout.py tests/test_intent_ar_policy.py tests/test_pi05_intent_ar.py
```

本地测试覆盖服务收发、固定种子的动作噪声、世界坐标 FK/IK、审查协议与动作边界、阶段选择，以及用物理环境替身驱动的叠方块评测循环。真实权重、物理仿真与在线 GPT 联动需要单独运行一局。

## 来源

- 训练代码从本地 future-robots 的 255b1e4 分出。内嵌评测树从 future-robots-eval 的 746b63341108246a1e933c2edfd2e9a2e450a657 导入，本分支扩展了叠方块的决策边界。
- [upstream](upstream/) 保留了本地 GPT-as-Policy 发布版中用于本实验的审查门控、双臂响应格式、动作编辑、验证及 stdio 传输代码，保留原许可证和声明。传输层适配 Windows，并关闭了原始 RPC 消息转储。该发布版 release-manifest.json 的 SHA-256 为 `bb46985a929a227049fdb6a657e4e747406d6c65b6cee5a8f6aeb1fb0ecd2f511`。原仓库的实验报告、历史结果和其他模拟器不参与本实验。

## amax 单机评测

工作区默认位于 `/data6/pxb/mutil-robots`。更新同一工作区的训练主库，并配置好工作区的 `load_env.sh` 和 `load_eval_env.sh` 后，可在研究仓库根目录的 tmux 中执行：

```bash
CUDA_VISIBLE_DEVICES=4 bash r1_gpt6/eval_stack4000.sh baseline
```

纠正组将末尾参数改为 `correct`，运行前在当前终端导出 `xb_OPENAI_API_KEY`。每次评测独立创建输出目录，服务绑定系统分配的回环端口。Alex 继续使用同一脚本通过 sbatch 提交。

## ACG-Bench task selection

Use `python -m r1_gpt6.rollout --help` for the eight task IDs. The default
is `stack_cubes`. Each task accepts the conditions in the paper's clean
23-pair table. The upstream `indomain` YAML is also used for the Reference
condition of the two held-out task families.

With the R1 service running, a one-control-step integration check is:

```bash
python -m r1_gpt6.rollout --task place_burger_fries --condition sync \
  --stage correct --reviewer codex --seed 1000 --max-sim-steps 1 \
  --port 20011 --output /tmp/r1-burger-sync
```

The outcome of a one-step episode is a startup check, not a success-rate
measurement. The evaluator retains condition and seed in the local logs.
The reviewer receives the active per-arm instructions without the condition
label or seed. Future phase instructions are only available in schedule mode.

To match the fixed release length from the earlier Stack Cubes experiment,
add `--release-policy matched50` to a `--stage correct` rollout for any task.

For the planning-only ablation, use `--task place_object_bowl_cabinet --stage plan_only`.
Each round uses one GPT plan followed by the original R1 chunk (up to 50 waypoints).
No action preview goes to GPT. Compare `selected.npy` with the executed prefix of `r1.npy`
and verify `gpt_reviews=0` in the episode metrics.

For the bowl-in-drawer experiment, use `--task place_object_bowl_cabinet --stage plan_correct --release-policy matched50`.
The planner receives RGB and robot measurements before R1, plus the previous decision and execution when available.
It can retry an earlier instruction independently for each arm. Each decision saves `plan_request.json` and
`plan.json` before inference, then the usual review and execution files. The benchmark phase configuration
is retained for scoring only. An invalid plan stops the episode without falling back to rules.
GPT reviews the full 50-waypoint candidate and returns `steps` equal to the
available chunk length, capped by the remaining waypoint budget. It returns
`correct_steps=0` for student or a positive prefix length for edit/eef.
The unedited suffix follows the original R1 targets. Environment termination
and the simulation-step budget can end execution before the chunk is complete.

## Pure GPT evaluation

After activating the simulation environment, run from the research checkout.
`generate` uses the two current arm instructions, camera views, measured joint
and TCP state, and the previous execution record. GPT chooses 1–50 paired TCP
waypoints each turn, capped by the remaining waypoint budget. The simulator
converts those targets to joint commands and observes again after execution.
This stage requires the simulation assets and the selected GPT backend. It does
not require an R1 process, checkpoint, or port. The default is Codex with
`gpt-6.2-sol` at `high` and a 4000-control-step budget.

```bash
python -m r1_gpt6.rollout --stage generate --task stack_cubes --condition indomain \
  --seed 1000 --output /tmp/gpt-stack-1000
python -m r1_gpt6.generate_batch --output /tmp/gpt-acg-batch \
  --tasks stack_cubes push_cubes --conditions indomain --episodes 2 --workers 2
python -m r1_gpt6.generate_batch --output /tmp/gpt-acg-batch --report-only
```

Omit task and condition filters to use all 23 supported pairs. Rerun the same
batch command to resume. It skips scored episodes and keeps earlier logs for
failed attempts. Workers share the selected simulation GPU and GPT backend.
`metrics.json` records `gpt_calls`, `r1_predictions`, and the numbers of policy
waypoints and simulation control steps.

### ACG-Bench GPT with optional R1

Use the six-task ACG R1 server with the same ACT and TOOL_REVIEW schema as RoboFactory.
Run `python -m r1_gpt6.generate_batch --stage tool_call --port 20011 --output RUN --episodes 2 --workers 1`.
The default matrix is 23 conditions, seeds 1000 and 1001, 4000 control ticks per episode.
Set `R1_GPT_EFFORT=medium` to match the RoboFactory tool experiment. Supply one GPU UUID per
worker with `--gpus` to distribute rendering. Use `--output RUN --report-only` to inspect results.

The controller sees a language goal specifying roles and order or synchrony, a fixed vocabulary
per task, RGB and robot proprioception. It never receives the benchmark phase or tracker state.
ACG uses paired inference even for a single requested arm. Only requested proposals reach review.
The other arm must use generated waypoints. Both routes use interpolated motion, so 1–50 waypoints
can take more than 50 simulation ticks. Metrics count one paired request as one R1 prediction.
The main score is environment task_success. Inspect the separate tracker for milestone compliance.

For Stack Bowls, the prompt describes the tray and nesting tolerances. The policy receives
no live bowl coordinates or subgoal flags. Both `direct` and per-arm `generate` use the
shared gripper commands, including opening before a regrasp. TCP tracking error does not
override the grip or truncate the action sequence.

Both benchmarks use the same skill_first policy in tool_call. Each act.json records
current visual evidence and a subgoal, route, skill and justification for each arm.
Matched skills go to R1 in one batch. For uncovered subgoals or observed recovery
needs GPT supplies points, either directly for all arms or during the joint review.
An aligned approach may continue across multiple 50-point predictions. GPT chooses
how many points to execute each round. Neither benchmark interrupts repeated holds.
The arm_routes metric counts arm decisions, while tool_calls counts batches.
Use a fresh output directory when switching strategies.

### ACG-Bench native phase scheduler with GPT review

Add `--scheduler acg` to `--stage tool_call` in generate_batch or rollout to use the
benchmark phase detector. The default `--scheduler gpt` keeps the skill-first ACT turn.
Native scheduling uses the evaluator's initial phase and checks transitions when the
cumulative executed waypoint count crosses a multiple of 50. The detector may use
simulator grasp flags. Only current arm instructions go to R1 and the review, without
the detector state, object coordinates or a future phase list. The current phase is
logged separately in phase.json. Each round uses one paired R1 prediction and one
GPT review (plus any retries), with the same adaptive per-arm modes and 1–50 shared
waypoints. Use a separate output directory for this comparison.
