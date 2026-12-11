# MultiUAV 当前算法实现现状

> 2026-12-09 Gate A 更新：连续 `(q,Theta)` 资源 MCO-A* 已实现并通过
> U=4 固定任务 2×2 控制实验。最新证据见
> `docs/v59/GATE_A_G2A_MCOA_IMPLEMENTATION_AND_CONTROL_20261209.md`。
>
> 2026-12-10 Gate B 更新：`(q,Theta,Q)` Level-2 Q-aware 资源搜索已实现。
> 真实 U4 固定任务均被 Level-1 服务充足短路；人工 450 MB 缓存不足用例触发
> Level 2。证据见
> `docs/v59/GATE_B_Q_AWARE_IMPLEMENTATION_AND_CONTROL_20261210.md`。

日期：2026-12-07  
用途：供外部模型审核，不作为论文最终稿或最优性证明  
项目：`MultiUAV-v2`  
状态：完整可行集成原型；部分模块仍为缩减实现

## 1. 审核摘要

当前 Proposed Method 不是端到端强化学习，也不是设计文档中 Algorithm 1–4 的
完全实现。它目前是一个可行解生成原型，核心结构为：

```text
GA / PSO 外层搜索
    -> 任务分配与访问顺序
    -> G2A 风险感知 A*
    -> 基础路径上传不足时的 Q-aware 服务绕行
    -> A2G edge-hold 上传调度
    -> 连续碰撞检查与局部绕行修复
    -> G2A / 缓存 / deadline / battery / 上传可行性检查
    -> 真实推进能耗与 makespan
    -> 反馈给外层 GA/PSO
```

最准确的整体定位是：

> 一个以 GA/PSO、G2A 风险 A*、A2G edge-hold 联合评价器为核心的
> 多 UAV 任务分配—轨迹—通信完整可行集成原型。

当前已经能够对 U=2/U=3/U=4 生成全约束可行轨迹，但尚不能宣称：

- 完整 Algorithm 1–4 实现；
- 全局最优；
- 统计显著；
- 三尺度在完全相同的最终外层算法配置下完成；
- Q-aware 已产生显著能耗收益；
- Cao 基线与本方法在同一 G2A 连续约束下直接可比。

## 2. 真正参与主算法决策的模块

### 2.1 外层 GA/PSO

外层搜索的决策变量是：

```text
一个包含 K 个任务的全局访问排列
```

当前每个规模固定：

```text
K/U = 6
```

因此全局排列被按连续 6 个任务切分：

```text
sequence[0:6]  -> UAV 0
sequence[6:12] -> UAV 1
...
```

当前有两代外层模式：

1. 旧 60-call GA 模式；
2. 新 full-fitness generational GA/PSO 模式。

旧 GA 的特点：

- 种群 24；
- 双地图 500 m 直线代理；
- 初始最多完整评价 4 个候选；
- 每代最多完整评价 2 个候选；
- 局部评价、Phase-I 修复和初始化共享 60-call 预算；
- 父代主要按 proxy 排名选择。

新 full-fitness 模式的特点：

- 所有初始个体均完整评价；
- 每代所有新个体均完整评价；
- GA 父代按真实 feasible-first 能耗选择；
- PSO pBest/gBest 由真实完整评价更新；
- proxy 只用于初始化、tie-break 和辅助排序；
- 最大代数为主要停止条件；
- 相同有序 routes 才允许缓存复用。

### 2.2 A* 轨迹层

当前轨迹层已实现：

- 10 m 网格；
- 8 邻域；
- 闭合起终点路线；
- G2A 风险代价；
- 首次进入任务 10 m 圆盘即采集；
- 后续任务从上一次实际入盘位置继续；
- 返航到共同 depot。

当前 A* 主要采用 Level-1 风格：

```text
状态以位置/累计轨迹为主
```

尚未完整实现设计中的：

```text
(q, t, Theta, Q, service-deficit) 多标签资源 A*
```

### 2.3 Q-aware 服务绕行

基础 A* 先生成一条 G2A 风险较低且较短的路径。

随后评价这条路径的 A2G 上传能力。如果基础路径无法满足上传需求，则触发
服务感知走廊搜索，尝试通过局部绕行获得更好的 A2G 上传条件。

准确定位：

- Q-aware 是基础路径上传不足时的回退机制；
- 它不是 Cao 原论文 MCO-A*；
- 它不会无条件触发；
- 当前 U=4 全种群样本中 Q-aware attempt 为 0，因为基础路径已满足上传；
- `attempt=0` 不能证明所有候选通信均可行，仍需结合失败漏斗解释。

### 2.4 Edge-hold 上传调度

当前实际执行采用的是 action-aligned edge-hold 调度：

- 按 A* action 的时间边界组织上传；
- 有正缓存时关联一个固定 A2G 扇区；
- 使用保守地图单元最小速率；
- 空缓存时释放扇区；
- 检查缓存、上传总量、关联冲突和最终清零。

准确的定位是：

- 它是当前实际可执行的上传见证；
- 不是简单的“整条路线选一个最好扇区”；
- 也不是任意连续时间片自由切换扇区。

### 2.5 碰撞检查与局部修复

当前检查：

- 对分段线性 trajectories 做连续两两最小距离检查；
- 安全距离 10 m；
- 前 3 s 有起飞豁免。

发生冲突时：

- 检测最早冲突窗口；
- 尝试有限组前瞻距离、绕行幅度和左右侧绕行；
- 修复后重新执行 G2A、上传、deadline 和 battery 检查。

当前修复是局部单窗口几何修复，不是完整多机全局协同重规划。

### 2.6 联合可行性评价

一个外层候选只有通过以下检查，才可标记为 `FEASIBLE`：

- 每架恰好 6 个任务；
- 所有任务恰好覆盖一次；
- 闭合返回共同 depot；
- 连续 G2A 期望中断不超过 5 s；
- 连续最小安全距离至少 10 m；
- A2G 上传完成；
- 返航缓存清零；
- 峰值缓存不超过 500 MB；
- makespan 不超过 1000 s；
- 单机推进能耗不超过 500 kJ。

联合评价器返回：

```text
FEASIBLE
INFEASIBLE
NOT_FOUND
```

其中：

- `FEASIBLE`：有完整可行见证；
- `INFEASIBLE`：某条已构造轨迹明确违反约束；
- `NOT_FOUND`：有限搜索/修复失败，不等价于数学不可行。

## 3. 当前目标函数与约束口径

理论目标为：

```text
E = sum_u (e_c * L_u + P_h * H_u)
```

其中：

- `L_u`：UAV u 的飞行距离；
- `H_u`：UAV u 的显式悬停时间；
- `e_c = 8.915013334359898 J/m`；
- `P_h = 168.49 W`。

当前正式轨迹没有显式悬停，因此：

```text
H_u = 0
E = e_c * sum_u L_u
```

也就是说，在当前实现中，所有约束满足后，最小化能耗实际上主要等价于：

```text
最小化机队总飞行距离
```

Makespan 不是目标函数项，只作为约束和报告指标。

## 4. 当前 U=2/U=3/U=4 结果

### 4.1 结果汇总

| 指标 | U=2 | U=3 | U=4 |
|---|---:|---:|---:|
| 任务数 K | 12 | 18 | 24 |
| 每机任务数 | 6/6 | 6/6/6 | 6/6/6/6 |
| 总推进能耗 | 173.188 kJ | 235.507 kJ | 281.291 kJ |
| Makespan | 486.412 s | 537.616 s | 437.389 s |
| 最小机间距离 | 27.60 m | 27.60 m | 10.61 m |
| 全部约束 | 通过 | 通过 | 通过 |

### 4.2 当前结果并非同一外层配置

需要明确说明：

- U=2、U=3 的上述结果来自旧的正式 60-call GA profile；
- U=4 的最新结果来自 full-fitness generational PSO；
- U=4 的公平 GA 十代结果与 PSO 得到相同最好能耗 `281290.964726 J`；
- 但 GA 使用了 256 次唯一完整评价，PSO 使用 168 次唯一评价并有 104 次缓存；
- 所以目前不能说 U=2/U=3/U=4 已经是在同一个最终外层算法配置下得到。

如果论文要报告统一 Proposed Method，下一步应：

1. 固定同一外层模式；
2. 固定同一种群规模与局部周期；
3. 对 U=2/U=3/U=4 重跑；
4. 使用多个 seed；
5. 再报告均值和不确定性。

## 5. 当前实现成熟度

### 5.1 已完成

| 模块 | 状态 |
|---|---|
| 双地图读取与查询 | 完成 |
| 固定 6 任务编码与解码 | 完成 |
| GA 外层搜索 | 完成 |
| full-fitness GA/PSO | 完成 |
| G2A 风险 A* | 完成 |
| 首次入盘采集 | 完成 |
| 连续 G2A 风险检查 | 完成 |
| Q-aware 服务回退 | 已接入 |
| A2G edge-hold 上传 | 完成 |
| 缓存传播与返航清零 | 完成 |
| 连续碰撞检查 | 完成 |
| 局部碰撞绕行修复 | 完成基础版 |
| deadline/battery 检查 | 完成 |
| 完整候选日志与轨迹输出 | 完成 |
| CAO MCO-A* + EEAP-PSO 基线 | 已完成独立实现 |

### 5.2 缩减实现

| 模块 | 当前限制 |
|---|---|
| 双地图 proxy | 500 m 直线采样，不是完整资源轨迹 |
| Q-aware A* | 基础路径服务不足时局部回退，不是全路线最优 |
| 碰撞修复 | 单冲突窗口局部绕行，不是全局多机重规划 |
| A2G 调度 | action-aligned edge-hold，不是任意时间连续切换 |
| Service LP/BvN | 主要用于诊断/证书，不控制实际轨迹 |
| 外层 GA | 旧 60-call 模式仍保留，与新 full-fitness 不统一 |

### 5.3 尚未完整实现

- 显式悬停边、悬停时长选择和 `P_h*H` 优化；
- `(q,t,Theta,Q)` 多标签资源 A*；
- Level-1/Level-2 两级轨迹搜索；
- 服务缺口驱动的完整 Phase-I 通信修复；
- 悬停删除和缩短的 Phase-II 节能精炼；
- 多冲突窗口、多机协同的全局绕行；
- 所有 allocation attempt 的统一 40 次硬计费；
- 全局最优性或严格下界证书。

## 6. Cao 基线现状

当前已有独立于 Q-aware 的 Cao 原生基线：

```text
G2A-only MCO-A*
-> 50 particles / 100 iterations / Nopt=20 EEAP-PSO
-> 当前多 UAV 固定六任务适配
```

### 6.1 Cao MCO-A*

- 10 m 栅格；
- 8 邻域；
- 状态包含位置和离散累计连续中断；
- 边平均中断概率达到 `kappa_th=0.5` 时累计；
- 低于阈值时清零；
- 单个 leg 的累计中断不超过 `T_max=5 s`；
- 每个 directed leg 独立从零开始；
- 所有点对预计算轨迹/距离矩阵。

### 6.2 U=4 Cao 结果

```text
600/600 directed MCO-A* legs successful
initial matrix energy = 216334.057 J
best matrix energy = 213737.755 J
improvement = 1.20%
50 particles x 100 iterations
```

按照 Cao 原文口径，状态为：

```text
FEASIBLE_CAO_PAPER_G2A
```

该结果通过了：

- Cao 论文逐 leg 10 m 边平均 G2A；
- separation；
- A2G upload；
- deadline；
- battery。

但同一完整 route 在 V5.9 的 0.05 s route-level 连续风险检查下仍失败：

```text
UAV0 max Theta = 5.0307 s
UAV1 max Theta = 6.0011 s
UAV2 max Theta = 4.9886 s
UAV3 max Theta = 5.1105 s
```

因此：

- Cao 在论文口径下可行；
- Cao 在 V5.9 当前连续口径下不可行；
- Cao 的 `213.737 kJ` 不能直接解释为“更低且满足所有当前约束”；
- 两种方法当前不是同一 G2A 语义下的可直接性能排名。

## 7. 当前最需要审核的问题

1. 论文主方法应选择旧 60-call GA，还是 new full-fitness GA/PSO？
2. 是否必须统一 U=2/U=3/U=4 的外层算法配置后，才能报告三尺度结果？
3. 当前只优化飞行距离、不包含显式悬停，是否足以支撑“能耗优化”叙事？
4. Q-aware 回退是否应作为主算法贡献，还是只作为内层可行修复？
5. Edge-hold 的 action-aligned 固定扇区规则是否就是最终冻结通信协议？
6. 是否需要把 Service LP/BvN 从主算法描述中降级为验证工具？
7. Cao 基线应采用原论文逐 leg 口径，还是必须统一到 V5.9 连续口径后比较？
8. 若保留 Cao 原论文口径，论文中是否明确声明两种 baseline 不可直接进行
   “同约束性能排名”？
9. 图件和方法章节应先简化为“GA/PSO + A* + edge-hold evaluator”，还是继续
   描述完整 Algorithm 1–4 目标架构？

## 8. 建议的下一步

### P0：先统一实验口径

固定一个 Proposed Method 外层配置，重跑 U=2/U=3/U=4。当前阶段不建议继续
混合旧 60-call GA 和新 full-fitness PSO 结果。

### P1：明确算法叙事边界

论文主方法建议暂时表述为：

```text
feasibility-aware hybrid task allocation and planning
```

即：

- 外层任务搜索；
- 内层 A* 轨迹；
- edge-hold 通信评价；
- 碰撞与资源约束返回真实反馈。

不要先宣称完整 Algorithm 1–4，除非补齐悬停和资源 A*。

### P2：决定 Cao 比较口径

建议同时保留：

- Cao-native：严格 10 m 边平均、逐 leg 独立状态；
- Cao-adapted-to-V5.9：若以后需要同连续约束比较，另行运行连续适配；

不能把两套结果混成一个排名表。

## 9. 主要代码与结果索引

```text
v59/optimizer.py            旧 60-call GA 外层
v59/full_fitness.py         full-fitness GA/PSO
v59/path_planner.py         G2A 风险 A*
v59/map_service_planner.py  Q-aware 服务走廊回退
v59/inner_evaluator.py      联合可行性评价器
v59/edge_hold.py            实际 A2G edge-hold 调度
v59/conflict_repair.py      局部碰撞绕行
v59/service_lp.py           Service LP 诊断
v59/bvn.py                  BvN 诊断
v59/proxy.py                双地图路线代理
v59/cao_mcoa.py             Cao 原生 MCO-A*
v59/cao_native.py           Cao 原生 EEAP-PSO
```

关键文档：

```text
docs/v59/V5_9_IMPLEMENTATION_AND_RESULTS_FOR_AUDIT.md
docs/v59/validation-status.md
docs/v59/R6_R8_OUTER_SEARCH_REVIEW_AND_IMPLEMENTATION.md
docs/v59/R10_AUDIT_RESPONSE_AND_NATIVE_CAO.md
```

当前轨迹图：

```text
results/figs_v59_current_u234_plain_trajectories_20261206/
```

当前 Cao 对照：

```text
results/figs_v59_u4_proposed_vs_cao_20261206/
results/v59_baseline/20261206_cao_native_mcoa_pso/u4_paper_average_leg_reset/
```

## 10. 一句话结论

当前算法已经能生成 U=2/U=3/U=4 的全约束可行解，核心可行性评价链已闭环；
但完整资源 A*、显式悬停、全局多机冲突修复和统一三尺度正式外层配置仍未完成。
因此现阶段应作为“完整可行集成原型”审核，而不是“最终算法已完成”审核。
