# V5.9-R5 当前算法实现、正式结果与缺口审核稿

> 文档性质：供外部 GPT 审核，不是论文正文。  
> 日期：2026-12-05 Asia/Shanghai  
> 仓库：`/Users/ganruijie.1/grj/MultiUAV-v2`  
> 分支：`feat/mac`  
> Git HEAD：`d3daa45`  
> 当前 V5.9/R5 代码、配置、结果和文档仍未提交。

## 0. 审核结论摘要

当前算法应表述为：

> **双电磁地图辅助的 Q-aware MCO-A* + 固定六点 GA + Evaluation and Feasibility Repair + edge-hold 通信评价 + 等量局部搜索的迭代启发式方法。**

当前已经完成：

- 真实 G2A 和 21 扇区 A2G 双地图接入；
- GA 联合搜索任务分配与巡检顺序；
- 每机固定 6 个任务，直接分块解码；
- A* 原始移动 action 成为通信 slot；
- action 内固定一个 A2G 扇区；
- 缓存 `Q`、时间、能耗和 G2A `Theta` 跨 action 传播；
- 真实地图服务感知走廊 A*；
- 跨 UAV 条件扇区预约；
- 全机队 edge-hold 独占调度；
- U=2/U=3/U=4 完整 60-call 单 seed 正式可行 profile。

当前不能表述为：

- 完整实现原推导中的 Algorithm 1–4 全部工程子步骤；
- 数学全局最优或局部最优；
- 通信子搜索完备；
- 包含完整显式悬停优化的最优解；
- 已接入正式对比基线。

内部关于可行性修复和节能精炼的思想保留，但论文级结构采用与 base paper
相近的“全局搜索 + 解码评价 + 局部精炼”。不再将 Phase-I/Phase-II 作为独立
论文算法贡献。

## 1. 冻结的论文级算法结构

```text
Dual-map Q-aware MCO-A*
-> fixed equal-six-task GA
-> Evaluation and Feasibility Repair
    - G2A risk-aware motion
    - A2G fixed-sector service propagation
    - cache Q propagation
    - edge-hold exclusive scheduling
    - bounded repair if infeasible
-> complete fleet energy evaluation
-> 2-opt / equal swap / paired relocate / 2-opt*
-> next GA generation
-> best verified feasible solution
```

与 Cao base paper 的对应关系：

| Cao paper | 当前方法 |
|---|---|
| MCO-A* | 双地图 Q-aware MCO-A* |
| PSO 全局搜索 | GA 全局排列搜索 |
| DP 解码与评价 | 固定六点直接解码 + 完整 edge-hold 评价 |
| 不可行批次成本为无穷 | 不可行/未找到候选不进入可行 archive |
| 2-opt | 2-opt 和等量局部算子 |
| 迭代收敛 | GA 多代迭代与 best-feasible archive |

## 2. 当前完整执行流程

### 2.1 输入与冻结参数

- 区域：4 km × 4 km；
- 地图：冻结 G2A coverage + 21 扇区 A2G 线性 SNR 地图；
- 上下行实际带宽：10 MHz；
- UAV 高度：100 m；
- 巡航速度：20 m/s；
- 每机固定 6 个任务；
- U=2/3/4 对应 K=12/18/24；
- 所有 UAV 同时从 `(2000,1700) m` 起飞；
- 返回共同起点且缓存清零才结束；
- 安全距离 10 m，起飞前 3 s 豁免；
- G2A 连续期望中断上限 5 s；
- 缓存上限 500 MB；
- 期限 1000 s；
- 电池上限 500 kJ；
- seed：`20261204`；
- 所有规模无 warm start。

### 2.2 外层 GA

- 染色体是全部任务的一个排列；
- 每 6 个位置直接分给一架 UAV；
- 切分位置固定，但任务编号和顺序由 GA 决定；
- 使用 OX、swap/inversion 变异和等量局部搜索；
- 不使用按任务编号固定分配的硬编码分组；
- 不使用 U=2 历史初始路线。

### 2.3 双地图粗代理

GA 使用 500 m 采样的双地图加法代理进行候选排序：

- 直线路段移动能耗；
- G2A 期望中断；
- A2G 最大固定边容量；
- 容量缺口；
- 缓存/期限风险。

代理只用于排序，不构成可行性、能耗上下界或最优性证书。

### 2.4 A* 空间与 action 时间

- 空间网格：10 m，8 邻域；
- 正交 action：0.5 s；
- 对角 action：`sqrt(2)/2 s`；
- 非网格起点使用 connector action；
- 任务圆盘首次进入点截断当前 action；
- 下一航段从精确入盘点开始；
- 简化折线只用于绘图；
- 通信调度只读取未简化的 action 序列。

### 2.5 基础 G2A 路径

每段先使用 G2A 风险感知 A* 生成基础移动路径。

最终整条轨迹还要执行：

- 连续 G2A `Theta` 峰值和末端检查；
- 连续两两最小距离检查；
- 任务首次入盘检查；
- 期限和电池检查。

### 2.6 固定扇区服务传播

对每条 action：

```text
如果 Q=0：不关联
如果 Q>0：选择且只选择一个扇区
```

action 内不能换扇区。`0.05 s` 只作为 fixed-sector 容量积分的最大子步长。

边服务量：

```text
S(e,m) = integral C_m(q(t)) dt
Q_next = max(0, Q - S(e,m))
```

如果缓存中途清零：

- 立即释放扇区；
- 不在当前 action 内连接其他扇区；
- 其他 UAV 只能在自己的后续 action 开始后接替。

### 2.7 真实地图 Q-aware 走廊 A*

如果基础路径服务不足，则在基础路径周围依次搜索：

```text
50 m -> 100 m -> 200 m
```

资源状态包含：

- 位置 `q`；
- 绝对时间 `t`；
- 累计能耗 `E`；
- G2A `Theta`；
- 缓存 `Q`。

每条候选边必须满足：

- 固定扇区容量传播；
- G2A 峰值限制；
- 首次进入下一任务时 `Q_pre + I_next <= Qmax`；
- 返航时 `Q=0`；
- 期限和剩余能量。

该搜索是有限走廊启发式，不声称全图完备。

### 2.8 跨 UAV 条件预约

顺序规划 UAV：

```text
UAV0 -> UAV1 -> UAV2 -> UAV3
```

前序 UAV 的独立扇区实际占用会作为后序 UAV 的条件预约。

预约只影响候选轨迹搜索。最终仍对所有 UAV 同时执行全局 edge-hold
重新分配，条件预约不能替代最终完整调度。

### 2.9 Edge-hold 通信调度

正式约束：

- 每条 action 固定一个扇区；
- 正缓存活动机恰好一个扇区；
- 空缓存释放；
- 同一扇区跨 action 可以保持；
- 同扇区异机实际占用不能正长度重叠；
- 前一 UAV 提前清零后，后一 UAV 只能在自己的后续 action 边界接替；
- 已在 action 中的 UAV 不能中途新建关联或换扇区。

调度策略：

1. 原始最大容量贪心；
2. 失败后最多 8 次确定性多起点扇区扰动；
3. 小型实例可使用有限 exact MILP；
4. 最终必须实际回放并检查约束，不能只看 LP 残差。

## 3. 模块实现状态

### 3.1 已实现并进入正式主流程

| 模块 | 文件 | 状态 |
|---|---|---|
| G2A/A2G 地图读取 | `v59/radio.py` | 完成 |
| 双地图粗代理 | `v59/proxy.py` | 完成 |
| GA/OX/变异 | `v59/assignment.py` | 完成 |
| 固定六点直接解码 | `v59/equal_block.py` | 完成 |
| 等量局部算子 | `v59/equal_block.py` | 完成 |
| 外层 GA 与 archive | `v59/optimizer.py` | 完成 |
| 10 m 风险 A* | `v59/path_planner.py` | 完成 |
| action 边界保留 | `v59/path_planner.py` | 完成 |
| 首次入盘截断与 connector | `v59/path_planner.py` | 完成 |
| 真实地图 Q-aware 走廊搜索 | `v59/map_service_planner.py` | 完成 |
| 条件扇区预约 | `v59/map_service_planner.py` | 完成 |
| 固定 action edge-hold 调度 | `v59/edge_hold.py` | 完成 |
| 多起点调度 | `v59/edge_hold.py` | 完成 |
| 完整内层检查 | `v59/inner_evaluator.py` | 完成 |
| 碰撞窗口修复 | `v59/conflict_repair.py` | 完成，有限窗口 |
| 完整机队 edge-hold 复核 | `v59/inner_evaluator.py` | 完成 |

### 3.2 已实现但仅作辅助、条件或有限验证

| 模块 | 当前边界 |
|---|---|
| 小型 edge-hold MILP | 最多 200 action、500 interval；尚未自动接管大型失败 |
| 服务缺口向更早航段反馈 | 整条路线重试 D0/half/all，不是事件级局部前缀重规划 |
| 前序 UAV 扇区预约 | 顺序条件预约，不是联合全局轨迹搜索 |
| 碰撞修复 | 只调整一个最差冲突窗口中的一架 UAV |
| 走廊 Q-aware A* | 50/100/200 m 启发式有限走廊，不完备 |
| 多起点 sector ordering | 启发式，不构成不可行证明 |

### 3.3 旧模型保留但退出正式执行

| 模块 | 当前状态 |
|---|---|
| 旧 0.05 s 逐区间重匹配 | 退出正式执行 |
| 旧 LP+BvN | 保留历史诊断，结果标为 `NOT_RUN` |
| 变长 Split-DP / Top-B | 保留代码兼容，不是正式解码器 |
| 原真实地图缩减原型结果 | 标记 `legacy_subinterval_matching_probe` |

## 4. 正式 U=2/U=3/U=4 结果

### 4.1 汇总

| 指标 | U=2 | U=3 | U=4 |
|---|---:|---:|---:|
| K | 12 | 18 | 24 |
| 每机任务数 | 6/6 | 6/6/6 | 6/6/6/6 |
| 总能耗 J | 173188.311 | 235507.068 | 281362.408 |
| Makespan s | 486.412 | 537.616 | 438.652 |
| 最小机间距 m | 27.596 | 27.596 | 10.607 |
| inner calls | 60/60 | 60/60 | 60/60 |
| GA generations | 16 | 13 | 11 |
| edge-hold witness | PASS | PASS | PASS |
| collision repair | 未触发 | 未触发 | FEASIBLE |

### 4.2 U=2

```text
UAV0: 10,12,11,6,5,3
UAV1: 4,2,1,8,7,9
```

- 能耗 `173188.311 J`；
- makespan `486.412 s`；
- 最小间距 `27.596 m`；
- service-aware fallback：0；
- source SHA-256：
  `1a5fa956c04d8be710c83e70ee6dea816f7c1d538f501065f9cad028bf67ebde`。

### 4.3 U=3

```text
UAV0: 14,15,6,11,18,17
UAV1: 9,7,16,8,10,12
UAV2: 4,2,13,1,3,5
```

- 能耗 `235507.068 J`；
- makespan `537.616 s`；
- 最小间距 `27.596 m`；
- service-aware fallback：0；
- source SHA-256：
  `3c2dc8a0912329892f49865e904c74955dd554a103d6da6fea60c11bd52b7014`。

### 4.4 U=4

```text
UAV0: 4,2,13,1,19,20
UAV1: 3,5,21,6,15,14
UAV2: 17,18,11,24,12,10
UAV3: 23,16,8,22,7,9
```

- 能耗 `281362.408 J`；
- makespan `438.652 s`；
- 最小间距 `10.607 m`；
- 碰撞窗口修复成功；
- source SHA-256：
  `26d62420442ec00fb822fed9c607042427cf7a76a0759a319ae7b2068e979134`。

U=4 的间距余量只有约 0.607 m，数值稳健性明显弱于 U=2/U=3。

### 4.5 共同通过项

三组正式解均通过：

```text
g2a                       PASS
separation                PASS
upload                    PASS
deadline                  PASS
battery                   PASS
```

包括：

- G2A `Theta <= 5 s`；
- 连续两两距离 `>= 10 m`；
- 每个任务恰好完成一次；
- action 内固定扇区；
- 异机扇区实际占用互斥；
- 峰值缓存 <= 500 MB；
- 最终缓存 0；
- 1000 s 期限；
- 500 kJ/机。

## 5. 双电磁地图是否真正进入算法

是。双地图分别进入：

1. 外层 GA 候选排序；
2. 基础 G2A 风险 A*；
3. 服务不足时的真实地图走廊 A*；
4. 每条 action 的固定扇区容量与 `Q` 更新；
5. 全机队 edge-hold 独占调度；
6. 最终上传可行性见证。

A2G 不是独立优化目标，也不是额外 SNR 权重。它用于服务可行性、容量传播和
独占调度。

U=2/U=3 最优路径没有触发替代 A2G 路径，说明基础 G2A 路线在冻结地图上已有
足够服务能力；但 A2G 地图仍参与容量检查、缓存更新和最终扇区分配。

## 6. 当前仍缺什么

### 6.1 论文主算法不必阻塞的工程增强

| 缺口 | 影响 |
|---|---|
| 大型失败 action-set 的 MILP/回溯 | 可能漏掉可行通信调度，增加 `NOT_FOUND` |
| 事件级通信缺口前缀重规划 | 当前修复是整条路线重试，不是最精细重规划 |
| 多冲突窗口、多机同时修复 | 当前碰撞修复只处理一个最差窗口 |
| Phase-II 式路径缩短 | 当前节能主要依赖 GA 和局部任务搜索 |

这些缺口会影响“实现完备性”表述，但不影响已完成 U=2/U=3/U=4 解的约束有效性。

### 6.2 模型覆盖缺口

- 当前正式解没有显式悬停；
- `P_h * H` 搜索和悬停删除尚未实际执行；
- 连续速度空间未展开，只允许 0/20 m/s；
- 真实无线切换时延没有建模，只采用 action 边界切换、零切换开销的冻结协议；
- A2G 使用确定性平均功率 SNR 代理，不是完整随机吞吐模型。

### 6.3 实验缺口

- 当前为单 map/task/method seed；
- 尚无正式基线对比；
- G2A-only 消融按用户决定推迟；
- TD3/D3QN 等学习基线尚未进入 V5.9 正式矩阵；
- 尚未做相同 seed 完整确定性重跑；
- U=4 最小间距数值余量较小，建议独立复算。

### 6.4 结果报告缺口

- U=4 发生过碰撞修复，修复后 route result 重构建时没有保留
  `service_fallback_count` 字段；
- 当前 U=4 依赖最终全机队 edge-hold PASS 和
  `planning_service_feasible=true`，但 route-level fallback 计数显示为 `null`；
- 正式结果 JSON 尚未记录完整源码哈希 manifest，只记录了结果 SHA。

## 7. 当前能否支撑论文

可以支撑：

- 双地图确实接入；
- 三尺度完整可行；
- Q-aware 服务传播；
- edge-hold 通信调度；
- 任务分配/顺序迭代搜索；
- 与 legacy 模型相比具有相近或更低的能耗；
- 当前结果为固定 seed/固定预算下的 best feasible scale probe。

仍不能支撑：

- 全局最优；
- 搜索完备；
- 已实现全部内部 Algorithm 1–4 工程步骤；
- 优越于 TD3/D3QN/文献系统基线；
- 多 seed 统计显著；
- 完整连续真实无线协议证书。

## 8. 建议外部 GPT 审核的问题

1. 当前“双地图 Q-aware MCO-A* + 固定六点 GA + Evaluation & Feasibility
   Repair + 局部搜索”的定位是否足以支撑论文主算法？
2. 内部可行性修复和节能精炼是否应完全合并进评价层和局部搜索，而不单列？
3. 当前 U=2/U=3/U=4 的完整可行结果是否足以冻结为 scale probe？
4. 大型 MILP/回溯缺口是否只需写成搜索完备性限制，而不阻塞主算法？
5. 当前 U=4 `10.607 m` 最小间距是否需要额外独立复算或增加安全裕量？
6. 当前没有触发 A2G 替代路径，论文应如何表述双图价值而不夸大？
7. 当前结果能否支持“双地图辅助”的贡献，还是必须补 G2A-only 消融？
8. 正式论文前最低限度必须补齐哪些项：基线、确定性复跑、轨迹图、source
   manifest，还是通信搜索后备？
9. 当前哪些结论可以由三组正式结果直接写，哪些必须写成 single-seed probe？
10. 论文级伪代码应如何在不引入 Phase-I/II 术语的前提下描述有限修复和局部
    精炼？

## 9. 关键文件

- 论文级定位：`docs/v59/paper-algorithm-positioning.md`
- 实现状态：`docs/v59/edge-hold-implementation-status.md`
- 正式结果汇总：`docs/v59/edge-hold-formal-results-status.md`
- 正式 U=2：`results/v59_validation/20261205_edge_hold_formal_u2/`
- 正式 U=3：`results/v59_validation/20261205_edge_hold_formal_u3/`
- 正式 U=4：`results/v59_validation/20261205_edge_hold_formal_u4/`
- 轨迹图：`results/figs_v59_edge_hold_trajectories_on_g2a_20261205/`

