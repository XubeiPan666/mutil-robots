# RoboFactory 逐臂训练指令

从 RoboFactory 原版 11 类任务的专家 HDF5 生成逐臂指令。输入目录使用
`<source>/<Task>/<Task>.h5`，输出为独立目录，每类任务对应一个 JSONL。
原始示范仍可供其他训练复用。

```bash
python scripts/robofactory/annotate_r1.py \
  --source "$PROJECT_WS/research/per-arm-replanning/robofactory-original/data" \
  --output "$PROJECT_WS/datasets/robofactory_r1_instructions_atomic_v1"
```

每条记录包含 HDF5 文件、轨迹键、动作帧数、按数字排序的机械臂 ID，以及
一组左闭右开的动作帧区间。每个区间为所有参与臂提供指令。
索引 `t` 对应观察 `obs[t]` 和该时刻下发的动作 `actions[t]`。
`summary.json` 给出覆盖情况和被拒绝的轨迹。存在被拒绝轨迹时，命令返回非零状态。

标注按专家程序的任务分工解释夹爪目标和关节运动。每段为每只臂指定一项操作。
放置指令覆盖搬运、对准和释放。共同抬升通过同一时段各臂分别收到抬升指令表示。
抓取和释放边界由夹爪命令确定，实际抓住物体仍需要接触信号或回放确认。
锤子抬升的结束点来自关节速度低谷，多臂叠方块的抬升结束点来自末臂进入静止。
正式训练前按任务抽查阶段切换和臂—物体对应关系。

此输出用于后续 R1 数据转换。联合训练入口还需要读取逐臂指令并支持
每个场景不同的机械臂数量。
