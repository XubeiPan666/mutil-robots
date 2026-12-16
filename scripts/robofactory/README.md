# RoboFactory 逐臂训练指令

从 RoboFactory 原版 11 类任务的专家 HDF5 生成逐臂指令。输入目录使用
`<source>/<Task>/<Task>.h5`，输出为独立目录，每类任务对应一个 JSONL。
原始示范仍可供其他训练复用。

```bash
python scripts/robofactory/annotate_r1.py \
  --source "$PROJECT_WS/research/per-arm-replanning/robofactory-original/data" \
  --output "$PROJECT_WS/datasets/robofactory_r1_instructions_atomic_v2"
```

每条记录包含 HDF5 文件、轨迹键、动作帧数、按数字排序的机械臂 ID，以及
一组左闭右开的动作帧区间。每个区间为所有参与臂提供指令。
索引 `t` 对应观察 `obs[t]` 和该时刻下发的动作 `actions[t]`。
`summary.json` 给出覆盖情况和被拒绝的轨迹。存在被拒绝轨迹时，命令返回非零状态。

每段的 `instructions[i]` 属于 `arm_ids[i]`，`prompt` 用 ` | ` 按相同顺序连接。取训练样本时用起始动作帧 `t` 选定当前阶段，并取同臂的观测和未来动作。每条示范有 T 个动作和 T+1 个观测；最后一个观测没有对应的新动作。完整英文指令见[逐任务阶段表](阶段与逐臂指令.md)。

专家移动一只臂时下发规划关节目标，空闲臂和开合夹爪阶段沿用当前实测关节角。标注器将目标与同一帧的实测角比较，以规划段第一帧重用实测起点的约定恢复运动边界。夹爪阶段用实际连续命令区间。这里标注的是专家下发的操作；物体接触和任务成功需要单独检查。

## V3 单卡 R1 Skill-LoRA 对照实验

在仓库根目录、训练 Python 环境下运行。先设置 `PROJECT_WS`、`FUTURE_PI05_PARAMS` 和一张卡的 `CUDA_VISIBLE_DEVICES` UUID。确保本仓库、`src` 和 `packages/openpi-client/src` 位于 PYTHONPATH 最前。

```bash
export WANDB_MODE=offline
python -m scripts.robofactory.train_skill_r1 --probe --exp-name skill-v3-probe \
    --checkpoint-base-dir "$PROJECT_WS/logs/skill-v3-probe"
python -m scripts.robofactory.train_skill_r1 --exp-name skill-v3-full \
    --checkpoint-base-dir "$PROJECT_WS/checkpoints"
```

短测用真实模型训练 5 步，正式实验从 π0.5 基座独立开始。默认 30000 步、每 5000 步保存、种子 42、批量 32、预测 50 步。必须准备 `datasets/robofactory_r1_instructions_atomic_v3` 和其中的 `atomic_plan.json`，沿用 V2 的状态与动作统计。入口检查 1650 条标注、逐臂样本数和全部 31 条指令的实际数据变换。

配置为 `pi05_robofactory_r1_skill_lora_atomic_v3`。每只臂按序列起点的指令选择一个技能，50 步内保持不变，跨段采样方式与共享 R1 一致。技能顺序见 `src/openpi/policies/robofactory_policy.py` 中的 SKILLS。10 套 Rank 4、Alpha 16 的 LoRA 覆盖动作专家的注意力与前馈层，视觉语言 LoRA 和动作输入输出层跨技能共享。采样权重与 AdamW 保持原设置。

评测时 `eval_r1.sh` 根据标准检查点目录选择新配置。自定义目录需设置 `RF_R1_CONFIG=pi05_robofactory_r1_skill_lora_atomic_v3`。规则控制器和 GPT 选词使用同一份 V3 阶段表。拾取切换结合夹爪、关节变化及示范时长估计，不能证明物体实际抬起。未指定新配置时仍走 V2。

## R1 混合训练入口

配置名为 `pi05_robofactory_r1_atomic_v2`，使用现有的 `scripts/train.py`。Alex 上从 `PROJECT_WS` 定位原版 HDF5、atomic_v2 和独立的归一化资产。旧 ACG-Bench 的配置名沿用 `pi05_intent_ar_r1_no_comm_fixed_order`。

每个训练索引对应一条轨迹中的一个动作时刻和一只真实机械臂。R1 的各臂共享权重，训练时按臂和动作帧等权抽样。四臂的一帧提供四个样本。单臂场景使用主相机，多臂场景使用全局相机和本臂的 agent 相机。缺失的本臂相机使用图像掩码。第二视角使用 R1 的私有图像槽位。

输入状态为七个实测关节角和两个手指关节位置之和（开口宽度，米）。目标为未来 50 条动作，七个关节相对于当前帧取增量，夹爪保留原控制命令。轨迹末尾重复最后一条动作。根据当前帧选取本臂指令。先对八个物理维度归一化，再补零至 32 维并编码指令和状态。

在项目的 Python 环境中执行以下 CPU 检查。统计程序逐轨迹读取关节数据，纳入所有真实臂、所有帧和全部未来目标。验证程序从每个任务取一条真实轨迹，核对首个阶段边界前后、末帧与动作填充，再使用缩小的视觉和语言骨干运行一次混合批次梯度检查。

```bash
export JAX_PLATFORMS=cpu
python scripts/robofactory/prepare_norm.py
python scripts/robofactory/check_r1.py
```

## amax 纯 R1 评测

在研究分支仓库根目录运行。首张 3090 加载权重，其余 3090 分别执行仿真。使用空闲卡的 UUID，输出路径需为尚未创建的绝对路径。

```bash
export PROJECT_WS=/data6/pxb/mutil-robots
mapfile -t cards < <(nvidia-smi --query-gpu=uuid,name,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 ~ /RTX 3090/ && $3+0 < 100 {print $1}')
SEED=1000 bash scripts/robofactory/eval_r1.sh "$PROJECT_WS/eval_runs/r1_$(date +%Y%m%d_%H%M%S)" "${cards[@]}"
```

默认加载 R1-RoboFactory-11Tasks-A6000/29999，可通过 R1_CHECKPOINT 指定同配置权重。保留原版的时间上限和评分。模型使用训练相机 320×240，每臂独立预测 50 个绝对关节目标，每次执行至多 10 点，每点一步。输出在 r1/live/种子/任务/attempt-*/episode 下。execution.json 记录阶段、指令、实际下发的夹爪命令和切换原因。

阶段表来自训练集的公共指令和各段时长中位数。控制器只接收本体状态和已下发的夹爪命令。移动阶段检查关节位移和时长，锤击前另检测停顿。开合阶段需要连续两帧满足命令和开口条件。多臂共同动作要求对应各臂同时达到阈值。夹爪开口只能近似判断抓持，规则没有自动重抓，可能误判或停在同一阶段。环境成功标志只用于终止和计分。

在训练环境中可离线复核，运行评测无需加载专家示范。

```bash
python scripts/robofactory/build_plan.py "$PROJECT_WS/datasets/robofactory_r1_instructions_atomic_v2" | diff - r1_gpt6/robofactory/atomic_plan.json
python -m scripts.robofactory.check_phase_replay
```

### 可选的 ACG 风格阶段控制器

默认 `R1_CONTROLLER=legacy` 保留旧规则。设置 `R1_CONTROLLER=acg` 或传入
`--r1-controller acg` 后，纯 R1 入口使用夹爪开合事件和关节运动调度阶段，
输出放在独立的 `r1_acg/live/<seed>` 下。逐步夹爪宽度在 execution.json 的
measured_widths 中，以米计。模型、相机、评分与步数上限保持原设置。

新规则参考 ACG-Bench 叠碗的开合检测。双指总开口低于 60 mm 标为闭合，
超过 62 mm 标为打开。切换需检测到对应方向变化，且连续两步符合夹爪命令和开口条件。
提前发生的变化会保留到被消费或反向变化。闭合事件不保证抓到物体，空夹也可能推进。
移动阶段要求有关节位移，满训练中位时长的一半后检测连续两步减速至近乎静止，
仍在运动时最早在中位时长的 1.5 倍后按位移切换。所有规则仅接收机械臂本体状态和夹爪命令。
在 OpenPI 训练环境运行 `python -m scripts.robofactory.check_phase_replay --controller acg`
可检查专家示范上的阶段时序，不能由此推断闭环评测成功率。

双服务模式将两个推理 GPU 的完整 UUID 用英文逗号连接，作为 eval_r1.sh 的第二个参数。
后续每个仿真 GPU 单独传入一个 UUID，按顺序轮流分给推理服务。推理卡支持 RTX A6000 和 RTX 3090，
仿真卡使用 RTX 3090。R1_PREFIX 默认为 10，阶段切换或回合结束时提前停止当前动作段。

### 纯 GPT 的腕部视角和控制步预算

在原版 RoboFactory 的 upstream 目录运行，确保研究仓库和当前目录均在 PYTHONPATH 中。
以下配置保留固定相机，另在每只臂的 TCP 上加装 ACG 的 120° 腕部相机。

```bash
python -m r1_gpt6.robofactory.batch "$RUN" --gpus "$GPU_UUID" \
  --seed 1000 --episodes 1 --acg-wrist --resolutions 320x240 --max-sim-steps 4000
python -m r1_gpt6.robofactory.report "$RUN/acg_wrist/steps_4000/320x240/live/1000"
```

每次 env.step() 计一个控制步，成功或正常终止时提前结束。省略 --max-sim-steps
沿用各任务原始时限。--wrist-camera 保留旧版 90° 手部机位，两个机位开关互斥。
加 --smoke 只检查一次控制步，不调用 GPT，结果写入单独的 smoke 目录。
