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
