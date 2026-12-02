# R1 与 GPT-6 的双臂协作实验

本分支在叠方块仿真中研究一个问题：两只机械臂各自按同一份 R1 策略生成动作后，让 GPT 同时审查两个候选，能否提高组合动作的成功率？训练沿用现有 R1，研究变量在闭环推理阶段。当前入口支持原始顺序、反序、同步、同步反序四种 clean 条件，每次启动运行一个条件、一个种子。

## 一次决策怎样发生

1. 仿真在同一时刻取全局相机和两路腕相机、每只臂的关节和夹爪状态，以及当前阶段的双臂指令。R1 服务接收一份成对的请求。R1 共享单臂参数，分别处理各臂私有输入，可以看全局图，臂间通信关闭。
2. R1 的模型内部生成关节增量。策略输出变换完成反归一化和关节绝对值恢复，HTTP 客户端收到 50 × 16 的绝对目标。前八维属于 panda-0，后八维属于 panda-1，各为七个关节和一个夹爪命令。夹爪正值张开、负值闭合。相同种子和提案序号生成相同的 R1 初始噪声，便于配对比较。
3. 审查器接收当前三张 RGB、上一决策的 RGB 与执行记录、实测机器人状态、阶段指令、同一世界坐标系中的两条 TCP 轨迹和夹爪序列。轨迹由机器人的前向运动学计算，无需模拟物体的未来。GPT 消息中的 left 和 right 固定指 panda-0 和 panda-1。
4. GPT 分别判断上次执行结果和下次动作意图，明确两只臂是跟随候选、保持原位，还是接受修正。接受修正要求有失败或意图不匹配的证据。相对位移上限为 5 cm，旋转上限为 0.35 rad。局部逆运动学验证可达性及关节范围；新目标通过原有 TOPP 和双臂同步控制进入仿真。该接口服务 RoboFactory 仿真实验。
5. 执行完前缀后重新观察并重新提案。C 选定的阶段作用于下一次 R1 请求。指标来自仿真和官方里程碑跟踪器。无效审查、不可达修正、超时或服务错误写入 error.json，并以异常结束，以便统计基础设施错误与策略任务失败。

| 模式 | GPT 的作用 | 每次执行的 R1 目标点数 |
| --- | --- | --- |
| baseline | 无，完整 R1 对照 | 50 |
| observe（A） | 记录判断和建议，执行原始 R1 | 50 |
| prefix | 无，检验缩短前缀本身的影响 | 默认 5 |
| correct（B） | 沿用官方阶段，选择 student、edit 或 eef | 1 至设定上限，默认最多 5 |
| schedule（C） | 在 B 上增加下一阶段选择，范围限定为该条件 YAML 的阶段 | 同 B |

设定 `--prefix 1` 可以让 prefix、B、C 的每次执行长度完全匹配。默认上限 5 时，B/C 还能改变重新决策的时机。各组默认预算同为 1500 个目标点；TOPP 插值后的物理步数随轨迹变化。研究入口在仿真终止或截断时停止，GPT 等待时间不占目标点预算。论文或官方脚本的结果应另列，并标明协议差异。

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

**Codex 账户**。A/B/C 会在仿真进程所在机器启动本地 `codex app-server`，要求个人 Codex CLI 已用 ChatGPT 账号登录，且账号可使用 `gpt-6-astra`。每个决策向该服务发送仿真 RGB、机器人状态、候选轨迹和指令，消耗该账号可用的 Codex 额度。模型和推理强度集中在 [reviewer.py](reviewer.py)，当前固定为 `gpt-6-astra / xhigh`。连接确认账号类型、提供方、模型名和推理强度。请在个人账户环境使用此入口；共享集群账号的凭据隔离与隧道部署可在部署阶段另行安排。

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
