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

现有 R1 的 `TokenizePair` 按竖线拆出两条私有指令，`PairInputs`、模型输入和动作也固定为双臂。双臂任务可复用这一文本接口。原始 HDF5 与 JSONL 仍需数据适配器，单、三、四臂还需适配样本和有效臂数。不要丢弃额外的臂，也不要把填充臂计入损失。生成训练输入时应使用观测中的关节状态，不可把当前动作目标当作当前状态。
