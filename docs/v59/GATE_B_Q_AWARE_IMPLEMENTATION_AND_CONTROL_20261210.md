# Gate B：Q-aware Resource MCO-A* 实现与固定任务控制实验

日期：2026-12-10  
范围：在 Gate A `(q,Theta)` 内核上加入 A2G 缓存状态 `Q`  
状态：Level-1/Level-2 核心已实现；真实 U4 任务均被 Level-1 短路

## 1. 实现结论

Gate B 本轮新增了：

- Level 1：`(q,Theta)` G2A 资源路径；
- Level 1 路径上的逐 action A2G 服务预测；
- 服务不足时的 Level 2 `(q,Theta,Q)` 资源搜索；
- 每运动边对 21 扇区分别积分；
- `Q' = [Q - S_e]^+`；
- 跨任务点 Theta、Q 和时间连续传递；
- 首次入盘前缓存约束和返航 Q=0；
- 多机最终 edge-hold 联合调度复验。

Gate C 起，新 full-fitness 主入口的默认 Proposed 轨迹模式为
`qaware_resource_mcoa`。旧 `service_aware`、`risk_astar`、
`resource_mcoa` 和 `cao_mcoa` 仅作为显式对照模式保留。

## 2. Level 1

Level 1 直接调用 Gate A 的连续 G2A Resource MCO-A*：

```text
state = (q, Theta)
g = e_c L
h = e_c d_lb
Theta_peak <= T_max
```

生成路径后，对路径每个 movement action 计算 21 个 A2G 扇区的固定动作容量。

### 2.1 逐扇区积分

对 action e 和扇区 m：

```text
S_e,m = ∫ C_m^A(q(t)) dt
```

实现使用与 edge-hold 相同的 `0.05 s` action 子区间和保守地图单元下界速率。

### 2.2 独享预测

```text
S_e = max_m S_e,m
```

禁止使用：

```text
∫ max_m C_m^A(q(t)) dt
```

### 2.3 Q 更新

```text
Q' = [Q - S_e]^+
```

当 `Q=0` 时不再占用扇区。

Level 1 服务预测通过当前 leg 的缓存目标时，保留 Level 1 路径，不触发绕行。

## 3. Level 2

仅当 Level 1 路径的服务预测无法满足：

```text
Q_arr + I_k <= Q_max
```

或无法在返航前清零时，进入 Level 2。

Level 2 状态：

```text
(q, Theta, Q)
```

同节点标签 Pareto 支配条件：

```text
E_A <= E_B
Theta_A <= Theta_B
Q_A <= Q_B
```

Level 2 仍保持：

- `g=e_c L`；
- `h=e_c d_lb`；
- G2A 为硬约束；
- 不加入 SNR 奖励、吞吐奖励或缓存软惩罚。

## 4. 任务路由与缓存约束

对任务 k，航段开始时缓存为 `Q_s`，可用服务容量为 `S_leg`，实际有效上传为
`B_leg <= min(Q_s,S_leg)`：

```text
Q_k^- = [Q_s - B_leg]^+
Q_k^+ = Q_k^- + I_k
```

收集前必须满足：

```text
Q_k^- + I_k <= 500 MB
```

`S_leg` 只用于判断服务容量余量；不得在计算 `Q_k^+` 时对已经扣减的入盘缓存
再次扣除服务。

返航目标：

```text
Q_return = 0
```

下一任务 leg 从上一任务首次入盘位置继续，并继承：

- 实际位置；
- `Theta_out`；
- `Q`；
- 当前路线时间。

## 5. 多机独立预测与联合证书

Q-aware 搜索先按单机、逐 action 选一个扇区预测。对后续 UAV，inner
evaluator 会把此前 UAV 的正缓存占用区间作为
`reserved_sector_intervals` 传入：

- 选中扇区必须与当前 action 的预计上传占用区间不冲突；
- 有时间预约时，标签支配还要求实际时间相同，再比较 `(E,Theta,Q)`；
- 无时间预约时，使用 `(E,Theta,Q)` Pareto 支配。

搜索结束后仍调用现有：

- edge-hold 独占调度；
- 0.05 s 低速率上传见证；
- 多起始扇区排序；
- 最终 Q=0 检查。

只有联合调度可行，inner evaluator 才返回 `FEASIBLE`。

## 6. 人工 Q 服务充足/不足测试

测试构造：

- 短路径 A：人工测试网格中的 20 m 路径，注入服务容量 100 MB；
- 长路径 B：绕行，服务 162 MB；
- 目标任务携带 200 MB；
- `Q_max=500 MB`。

该用例使用人工容量注入，仅验证搜索逻辑。20 m 路径在 20 m/s 下约 1 s，
100 MB 对应约 800 Mbps，不对应真实 10 MHz 场景带宽。

### 6.1 Q_start=370 MB

需要服务：

```text
max(0, 370+200-500)=70 MB
```

短路径 A 可提供 100 MB，因此保留 Level 1：

```text
Q_out=270 MB
路径长度=20 m
```

### 6.2 Q_start=450 MB

需要服务：

```text
max(0, 450+200-500)=150 MB
```

短路径 A 只有 100 MB，不合法；Level 2 选择更长但服务不少于 150 MB 的路径：

```text
Q_out<=300 MB
路径长度>20 m
```

该用例证明 Level-2 是实际路径搜索，不是事后容量公式替换。

## 7. 专项测试

新增：

```text
tests/test_v59_qaware_resource_mcoa.py
tests/test_v59_qaware_feedback.py
```

覆盖：

1. Q_start=370 MB 保留短路径；
2. Q_start=450 MB 才触发 Level 2 并绕行；
3. 禁止 Level 2 时返回 `INSUFFICIENT_SERVICE`；
4. 跨任务采集和返航 Q 连续传递；
5. 同节点低能耗高 Q 与高能耗低 Q 标签互不支配；
6. 零长度 action 不产生上传服务。

反馈专项覆盖：

1. 返航 terminal Q 缺口增加一次对应 UAV 服务余量；
2. 联合调度失败后以实际缺口重评并恢复 `FEASIBLE`；
3. 缺口持续时最多重试 3 次并停止；
4. 无缺口时不进行无意义重试；
5. 中间巡检采集 `queue_bits > buffer_limit_bits` 的缓存溢出缺口；
6. 合成端到端：首轮 Level 2 路径经实际联合调度丢 20 MB，反馈服务余量，
   第二轮选择不同且更长路径，重新调度后全部约束通过。

专项结果：

```text
11 passed
```

2026-12-11 最终源码状态全量回归：

```text
653 passed in 467.47s
```

> 注：原 R16 中记录的 651 项是反馈修改前结果；当前源码、配置和结果按
> 653 项回归封存。

## 8. U=4 固定任务控制实验

固定任务组合：

- Proposed；
- Cao-native。

分别运行：

- Level 1 only；
- Level 1 + Level 2。

### 8.1 汇总

| 任务组合 | 模式 | 状态 | 能耗 J | Makespan s | Q-aware triggers |
|---|---|---|---:|---:|---:|
| Proposed | Level 1 only | FEASIBLE | 213967.179 | 325.631 | 0 |
| Proposed | Level 1+2 | FEASIBLE | 213967.179 | 325.631 | 0 |
| Cao | Level 1 only | FEASIBLE | 211105.069 | 317.967 | 0 |
| Cao | Level 1+2 | FEASIBLE | 211105.069 | 317.967 | 0 |

四组均通过：

- G2A；
- separation；
- A2G upload；
- deadline；
- battery。

### 8.2 结果解释

真实 U4 任务中，Level 1 路径已经满足服务需求：

- Q-aware 触发次数为 0；
- Level 1 与 Level 1+2 轨迹和能耗完全相同；
- 这是正确的短路行为；
- 真实地图未触发不代表 Level 2 未实现；
- 人工 450 MB 用例已经证明 Level 2 能选择不同路径；
- 当前真实任务不能证明双地图相对 G2A-only 有额外收益。

### 8.3 预测与实际联合调度

所有有完整 action 边界映射的 leg：

```text
max |actual joint upload - reserved-sector prediction| < 1e-12 MB
```

最终：

```text
最终队列 = 0
```

因此独立 Q 只作预测，实际 edge-hold 才是证书。

Proposed 有 1 架 UAV 经过碰撞修复，修复后 action 序列改变，原 Q-aware
逐 leg 预测元数据不直接映射到新 action 边界。碰撞修复分支随后：

- 用修复后的实际折线重新生成 action；
- 重新计算轨迹时间、终点时间、能量和 G2A `Theta`；
- 以新 action 重新构造缓存集合事件；
- 对全部 UAV 重新执行 edge-hold 多扇区通信调度；
- 重新计算 peak queue、上传量、终态 Q 和全部联合约束。

因此缺少的是修复航段的逐 leg 预测元数据映射，不是最终时间、Theta、Q 或
通信资源占用沿用旧值。按 R16 的验收口径，不需要为此再开发固定前缀增量
重规划算法。

### 8.4 缺口的联合调度失败语义

评价器只有在联合调度和独立服务预测同时可行时才返回 `FEASIBLE`。若
edge-hold 或保守服务见证失败，则返回 `NOT_FOUND`，而不是数学不可行。

有限反馈会识别两类实际缺口：

```text
terminal: max(0, final_queue_bits[u])
intermediate: max(0, collection.queue_bits - buffer_limit_bits)
```

若存在缺口，则只增加对应 UAV 的服务余量并整条 fixed-partition 重评，最多
3 次。该方式已被接受，不要求固定真实可行前缀的增量重规划。

## 9. 证据文件

代码：

```text
v59/resource_mcoa.py
v59/inner_evaluator.py
v59/parallel_eval.py
v59/qaware_feedback.py
tests/test_v59_qaware_resource_mcoa.py
tests/test_v59_qaware_feedback.py
experiment/run_v59_qaware_planner_control.py
experiment/run_v59_full_fitness.py
experiment/analyze_v59_qaware_ga.py
plots/plot_v59_qaware_ga_convergence.py
```

真实固定任务控制结果：

```text
results/v59_validation/20261210_qaware_planner_control_u4_feedback/
  v59_u4_qaware_planner_control.csv
  v59_u4_qaware_planner_control.json
  v59_u4_qaware_planner_control_legs.csv
```

首次控制结果保留在：

```text
results/v59_validation/20261210_qaware_planner_control_u4/
```

## 10. Gate B 验收状态

1. 已加入其他 UAV 的正缓存占用区间过滤和时间条件支配，但预约来自逐机规划
   后的保守占用，最终仍由 edge-hold 联合调度重新确认。
2. 有限实际缺口反馈已同时覆盖 terminal Q 缺口和中间采集缓存溢出，并已在
   合成端到端用例中触发修复。真实 U4 控制任务首轮即可行，因此没有人工制造
   重试。
3. 碰撞修复改变 action 边界后，逐 leg 独立服务预测和实际调度的逐段对应仍
   不完整；但最终时间、Theta、Q 和通信资源占用均基于修复后动作完整重算。
4. `qaware_resource_mcoa` 已接管新 full-fitness 主入口；普通候选、并行评价、
   局部精炼和最终 certificate 均使用该内核。
5. 尚无真实地图上的 Q-aware 触发案例，不能宣称双地图增益。
6. 原 60-call 结果保留；Gate C 使用全种群完整评价，不再使用 Top-4/Top-2
   硬筛选或 60-call 上限。

## 11. 结论

Gate B 的 Level-1/Level-2 Q-aware 资源内核、有限通信缺口反馈和联合调度
证书已经完成。

当前真实 U4 任务均服务充足，因此正确保留 Level 1 短路，没有人为制造绕行。

真实地图上仍不能宣称“双地图相对 G2A-only 已获得能耗收益”；该问题需要
后续独立消融，不应由本轮 Gate B 验收推断。
