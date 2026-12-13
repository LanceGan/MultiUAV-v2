# MultiUAV-v2 算法实现现状审核稿

日期：2026-12-12  
分支：`feat/mac`  
最新已推送提交：`ada7fdbed5251a92b03ff32523a15fe7c1694a40`  
用途：供外部 GPT 审核算法设计、实现完整性、实验证据和下一步优先级  

## 1. 执行摘要

当前代码已形成一套可运行的分层算法框架：

```text
GA-Based Hierarchical Optimization
  ├─ Global Search Layer：染色体、分组、交叉、变异、精英保留
  ├─ Decoding & Evaluation Layer：
  │    ├─ Dual Radio Map-Aided MCO-A*
  │    ├─ 通信缓存与传输预测
  │    ├─ 碰撞修复
  │    ├─ edge-hold 多扇区联合调度
  │    └─ G2A / 分离 / 上传 / deadline / battery 全约束验证
  └─ Local Refinement Layer：合法等量局部搜索、2-opt 类邻域
```

论文中计划保留两个主要算法：

1. **Dual Radio Map-Aided MCO-A***
2. **GA-Based Hierarchical Optimization**

目前已经确认：

- 两个主算法的源码和实验入口均已实现；
- Q-aware 双地图 MCO-A* 已接入 full-fitness GA 主入口；
- 普通候选、并行评价、局部精炼和最终 certificate 均调用新版 Q-aware 内核；
- U=4、K=24 的 full-fitness GA 能找到并通过全部约束的可行解；
- 最终源码状态完整回归为 `653 passed`；
- 代码已推送到 `origin/feat/mac`。

目前尚未确认：

- GA 已经收敛；
- 双地图相对 G2A-only 已经产生真实能耗收益；
- Q-aware MCO-A* 在合理预算下具有足够高的搜索召回率；
- 结果已在多个 seed、U=2/U=3/U=4 和大 generation 下完成统计验证。

当前最关键瓶颈不是 GA 本身，而是 **Q-aware MCO-A* 的搜索召回率与计算开销**。

## 2. Algorithm 1：Dual Radio Map-Aided MCO-A*

### 2.1 Level 1：G2A Resource MCO-A*

核心源码：

```text
v59/resource_mcoa.py
```

主要类：

```text
ResourceMCOAStarPlanner
```

搜索状态：

```text
state = (q, Θ)
```

其中：

```text
q  = 网格位置
Θ  = 到当前节点为止的累计期望连续中断时间
```

搜索代价：

```text
g(n) = e_c · L(n)
h(n) = e_c · d_lb(n)
```

约束：

```text
Θ_peak <= Θ_max
```

实现特性：

- G2A 连续中断是硬约束，不是软惩罚；
- 边内部检查连续中断峰值；
- `Theta` 跨航段传递；
- 同一节点维护 `(能耗, Theta)` Pareto 标签；
- 使用实际飞行距离乘巡航推进能耗作为累计代价；
- 支持巡检任务点、首次入盘和共同返航点；
- 不引入 SNR 奖励、吞吐奖励或通信软目标。

### 2.2 Level 2：A2G Q-aware 扩展

核心类：

```text
QAwareResourceMCOAStarPlanner
```

Level 2 状态：

```text
state = (q, Θ, Q)
```

其中：

```text
Q = UAV 当前待上传缓存
```

已实现：

- 对每个 movement action 分别计算 21 个 A2G 扇区的固定动作容量；
- 使用逐扇区保守下界：

```text
S_e = max_m S_e,m
```

- 禁止错误使用：

```text
∫ max_m C_m(q(t)) dt
```

- 缓存更新：

```text
Q' = [Q - S_e]^+
```

- 中间巡检点检查缓存约束；
- 返航终端要求 `Q=0`；
- 其他 UAV 的通信占用作为 `reserved_sector_intervals` 输入；
- 有时间预约时，标签支配额外要求真实时间一致；
- Level 1 通信服务充足时直接保留 Level 1 路径；
- 仅在 Level 1 服务不足时进入 Level 2。

### 2.3 Q-aware 触发语义

当前 Level 2 触发定义为：

```text
Level 1 路径的 A2G 服务预测不能满足当前或返航缓存目标
```

它不是“任意时刻的 Q 更新”，也不是“所有路径都调用 Level 2”。

## 3. 联合评价、碰撞修复与通信调度

核心源码：

```text
v59/inner_evaluator.py
```

一个候选的完整评价流程为：

```text
任务分区
→ 每架 UAV 规划闭环轨迹
→ G2A 连续中断复验
→ 多 UAV 分离检查
→ 碰撞修复
→ 基于修复后动作重新计算时间、Theta、Q
→ edge-hold 联合扇区调度
→ 缓存与最终上传检查
→ deadline、battery、separation、G2A、upload 联合判定
```

只有全部检查通过，评价器才返回 `FEASIBLE`。

### 3.1 碰撞修复后的重算

碰撞修复改变某架 UAV 的 action 边界后，代码会：

- 用新折线重新生成 movement actions；
- 重新计算结束时间、能量和 G2A `Theta`；
- 重新构造巡检采集事件；
- 对所有 UAV 重新执行 edge-hold 通信调度；
- 重新计算峰值缓存、上传量和最终 Q；
- 重新计算全部联合约束。

当前已知限制：

- 修复航段的逐 leg Q-aware 服务预测元数据不能直接映射到新 action 边界；
- 但最终证书不是沿用旧数据，而是基于修复后轨迹完整重算。

### 3.2 有限通信缺口反馈

核心源码：

```text
v59/qaware_feedback.py
```

支持两类实际缺口：

```text
terminal Q deficit:
max(0, final_queue_bits[u])
```

```text
intermediate buffer overflow:
max(0, collection.queue_bits - buffer_limit_bits)
```

若存在缺口：

- 增加对应 UAV 的服务余量；
- 整条 fixed partition 重新评价；
- 最多 3 次；
- 无缺口时不重试；
- 每次评价仍使用完整联合评价器。

当前采用整条 fixed-partition 重评，不要求固定前缀的增量重规划。

## 4. Algorithm 2：GA-Based Hierarchical Optimization

核心源码：

```text
v59/full_fitness.py
experiment/run_v59_full_fitness.py
```

### 4.1 Global Search Layer

已实现：

- 不同初始染色体；
- 固定六任务分区的等量解码；
- tournament parent selection；
- ordered crossover；
- mutation；
- swap mutation；
- elite preservation；
- 不同染色体安全缓存复用。

### 4.2 Decoding & Evaluation Layer

当前 full-fitness 主入口默认：

```text
planner_mode = qaware_resource_mcoa
allow_level2 = true
```

普通候选、并行评价、局部精炼和最终 best certificate 均使用同一 Q-aware 评价路径。

不再使用：

- Top-4 / Top-2 粗代理硬筛选；
- 60-call 总预算；
- 粗代理作为父代适应度。

适应度排序为：

```text
FEASIBLE: (0, actual_energy_J, deterministic_tie_break)
INFEASIBLE: (1, ...)
NOT_FOUND: (2, service_deficit, deterministic_tie_break)
```

因此实际可行能耗直接决定父代、精英和 gBest。

### 4.3 Local Refinement Layer

已实现：

- 合法等量 block 局部邻域；
- 2-opt 类序列调整；
- 局部候选同样走完整 Q-aware 评价；
- 只有局部候选变成新的历史最好值时才计为 accepted。

## 5. 已完成验证

### 5.1 全量回归

最终源码状态：

```text
653 passed in 467.47s
```

### 5.2 Q-aware 资源规划专项

```text
tests/test_v59_qaware_resource_mcoa.py
tests/test_v59_qaware_feedback.py
```

合计：

```text
11 passed
```

覆盖：

- `Q_start=370 MB` 保留短 Level 1 路径；
- `Q_start=450 MB` 触发 Level 2 并绕行；
- 禁止 Level 2 时返回 `INSUFFICIENT_SERVICE`；
- 跨任务和返航 Q 连续传递；
- `(E,Theta,Q)` 非支配标签；
- terminal Q 缺口反馈；
- 中间采集缓存溢出反馈；
- 调度失败后重评恢复；
- 持续缺口最多 3 次；
- 无缺口不重试；
- 合成端到端：

```text
Level 2 路径
→ 联合调度产生 20 MB 缺口
→ 增加服务余量
→ 重新选择不同更长路径
→ 全部约束通过
```

### 5.3 固定任务控制实验

U=4 固定任务组合：

| 任务组合 | Level 1 only | Level 1+2 |
|---|---:|---:|
| Proposed | 213967.179 J | 213967.179 J |
| Cao-native | 211105.069 J | 211105.069 J |

四组均通过：

```text
G2A / separation / upload / deadline / battery
```

真实任务中 Level 2 触发次数为 0，原因是 Level 1 服务已经充足。这是正确短路，不应人为制造绕行。

对于存在完整 action 边界映射的 leg：

```text
max |actual joint upload - reserved-sector prediction| < 1e-12 MB
```

Proposed 有 1 架 UAV 经过碰撞修复，其逐 leg 预测元数据不能直接映射，但最终 edge-hold 调度完整重算并通过。

### 5.4 U=4 full-fitness GA 诊断

配置：

```text
U = 4
K = 24
population = 24
generations = 5
seed = 20261204
workers = 6
planner = qaware_resource_mcoa
allow_level2 = true
max_full_evaluations = disabled
```

结果：

| 指标 | 结果 |
|---|---:|
| 完整适应度评价 | 138 |
| 缓存命中 | 0 |
| 可行候选 | 19 |
| 可行率 | 13.768% |
| 历史最好可行能耗 | 213598.330 J |
| Makespan | 323.619 s |
| 最终状态 | FEASIBLE |
| 搜索时间 | 1215.446 s |
| 最终 certificate | 39.415 s |
| Level 2 触发 | 0 |
| 通信缺口反馈重评 | 0 |
| 峰值缓存 | 299.641 MB |
| 缓存上限 | 500 MB |
| 实际总上传量 | 4574 MB |
| 规划必要服务量 | 725.917 MB |
| 聚合通信服务余量 | 3848.083 MB |
| 平均有效上传速率 | 9.390 MB/s |

最终逐机结果：

| UAV | 任务顺序 | 能耗 J | 结束时间 s | G2A 最大 Theta s |
|---:|---|---:|---:|---:|
| 0 | 9,7,22,8,16,23 | 57701.294 | 323.619 | 4.901 |
| 1 | 10,12,24,11,18,17 | 57572.964 | 322.899 | 2.967 |
| 2 | 14,15,6,21,5,3 | 49360.753 | 276.841 | 4.643 |
| 3 | 20,19,1,13,2,4 | 48963.320 | 274.612 | 4.984 |

全部检查：

```text
g2a       = true
separation= true
upload    = true
deadline  = true
battery   = true
```

## 6. GA 当前停滞的真实原因

138 个候选中有 119 个 `NOT_FOUND`：

| 失败原因 | 数量 |
|---|---:|
| Q-aware expansion budget exhausted | 112 |
| per-node label cap exceeded | 7 |
| 固定见证下数学不可行 | 0 |

当前每个 Q-aware leg：

```text
max_expansions = 10000
max_labels_per_node = 128
```

所以当前高失败率必须解释为：

```text
搜索预算不足或搜索不完整
```

不能解释为：

```text
这些任务组合在数学上不可行
```

第 0 代最优值为 213598.330 J，之后 5 代没有改善。

可行候选确实参与了 GA：

- 19 个可行候选；
- 13 个被选作父代；
- 2 个进入精英；
- 第 0 代 4 个可行初始解全部参与父代；
- 第 5 代局部精炼尝试 4 个；
- 局部最好值 213957.071 J，未超过全局最好值，因此 local accepted = 0。

因此，当前停滞不是“可行精英只存 archive 不参与繁殖”，而是完整可行候选数量不足，限制了 GA 的有效选择压力。

## 7. 当前结论边界

### 可以确认

- Proposed 主入口已使用 Q-aware dual-map MCO-A*；
- GA 普通候选、并行评价、局部精炼和最终 certificate 均走新版内核；
- 父代和精英使用实际可行推进能耗；
- 最终 U=4 解通过全部已实现约束；
- 碰撞修复后的最终联合调度完整重算；
- terminal Q 和中间缓存溢出反馈均已实现并有端到端测试；
- 5 代 full-fitness GA 没有形成进一步收敛。

### 不能确认

- 当前 119 个 `NOT_FOUND` 中哪些在更高预算下会变成可行；
- 双地图相对 G2A-only 的最终能耗收益；
- 当前 GA 在多 seed 下是否稳定；
- 30、50、100 代后的表现；
- Proposed 是否已经优于 Cao-native。

特别需要避免的错误表述：

- 不能把 119 个 `NOT_FOUND` 写成 119 个不可行任务；
- 不能因为真实 U=4 的 Level 2 触发为 0，就声称 Level 2 未实现；
- 不能把固定控制组合的 211105.069 J 和 213967.179 J 混成 full-fitness GA 成绩；
- 不能宣称已经有真实地图上的双地图能耗收益；
- 不能宣称当前 GA 已收敛。

## 8. 当前最优先的下一步

### P0：Q-aware MCO-A* 搜索召回率专项

建议固定当前物理模型、地图、任务实例和初始化，建立一个有代表性的失败候选集合：

- expansion budget 耗尽候选；
- label cap 超出候选；
- 同一候选不同 level/方法来源；
- 包含中间 leg 和 return leg 失败。

然后执行预算敏感性：

```text
max_expansions ∈ {10k, 20k, 50k, 100k}
max_labels_per_node ∈ {128, 256, 512}
```

记录：

- 是否变成可行；
- expansions；
- labels created / pruned；
- 每个节点活跃标签数；
- 运行时间；
- 失败究竟是预算、标签上限还是固定见证不可行。

目标不是简单加大预算，而是定位标签爆炸的来源。

### P1：搜索效率改进

根据 P0 结果优先研究：

- 更严格但正确的时间条件标签支配；
- 减少无意义的 Q 状态分裂；
- 更完整地复用静态 action capacity profile；
- 相同起点、终点、Theta、Q 状态的安全缓存；
- 更有针对性的目标导向启发式；
- 只保留必要的 Pareto 标签。

暂不建立固定路径库，不修改通信和能耗目标。

### P2：用相同条件重跑 U=4 full-fitness GA

搜索召回率改善后，保持：

```text
same seed
same initial population
same population size
same maps
same task data
same constraints
same 5 generations
```

比较：

- 可行率；
- 平均评价时间；
- 每代最好可行能耗；
- 父代和精英中可行解数量；
- Level 2 和反馈触发次数；
- 是否仍存在第 0 代后不改善。

只有召回率明显改善后才考虑扩展到 10 代。

### P3：双地图收益消融

在相同固定任务组合下比较：

```text
G2A-only Resource MCO-A*
vs
Dual Radio Map Q-aware MCO-A*
```

需要明确回答：

- A2G 地图是否改变路径；
- 改变多少能耗；
- 是否减少缓存等待或上传违约；
- 额外计算是否值得。

### P4：多 seed 与完整对比实验

在搜索瓶颈解决后，再进行：

- U=4 多 seed；
- Proposed vs Cao-native；
- 现有基线统一约束验证；
- U=2/U=3 规模扩展；
- 统计检验和完整论文图表。

## 9. 代码和证据位置

核心算法：

```text
v59/resource_mcoa.py
v59/inner_evaluator.py
v59/full_fitness.py
v59/qaware_feedback.py
v59/parallel_eval.py
```

实验入口：

```text
experiment/run_v59_full_fitness.py
experiment/run_v59_qaware_planner_control.py
experiment/analyze_v59_qaware_ga.py
```

主要报告：

```text
docs/v59/GATE_A_G2A_MCOA_IMPLEMENTATION_AND_CONTROL_20261209.md
docs/v59/GATE_B_Q_AWARE_IMPLEMENTATION_AND_CONTROL_20261210.md
docs/v59/GATE_C_Q_AWARE_FULL_FITNESS_20261211.md
```

正式 U=4 诊断结果：

```text
results/v59_gate_c/20261211_u4_n24_g5_qaware_v4/
```

关键结果文件：

```text
full-ga-u4-n24-g5-seed20261204_profile.json
full-ga-u4-n24-g5-seed20261204_candidates.csv
full-ga-u4-n24-g5-seed20261204_events.jsonl
analysis/qaware_ga_summary.json
analysis/qaware_failure_summary.csv
analysis/qaware_final_communication_summary.csv
analysis/v59_u4_qaware_ga_convergence.png
analysis/v59_u4_current_trajectories_plain.png
```

Gate B/C 封存：

```text
results/v59_validation/20261211_gate_b_c_closure_frozen/
```

## 10. 建议 GPT 重点审核的问题

1. 当前“两个主算法”的论文结构是否成立？
2. Q-aware Level 1/Level 2 的触发条件和缓存公式是否正确？
3. “Level 1 服务充足就短路”是否符合论文算法叙事？
4. 当前 G2A 硬约束、A2G 缓存约束和实际 edge-hold 证书的关系是否清楚？
5. `(q,Theta)` 和 `(q,Theta,Q)` 的 Pareto 标签支配是否充分？
6. 当前 10k expansion / 128 label cap 的 `NOT_FOUND` 语义是否处理正确？
7. 下一步应优先优化标签支配、目标导向搜索，还是并行算力？
8. 何时可以认为搜索召回率足以支持 10–100 代 GA？
9. 双地图收益消融应采用哪些固定任务组合和评价指标？
10. 当前结论是否有过度声明或遗漏的公平性比较？

## 11. Git 与复现状态

已推送：

```text
origin: https://github.com/LanceGan/MultiUAV-v2.git
branch: feat/mac
commit: ada7fdbed5251a92b03ff32523a15fe7c1694a40
message: feat(v59): implement dual-map MCO-A* and full-fitness GA
```

当前未提交：

- `.DS_Store`；
- `.cache/`；
- `.matplotlib-cache/`；
- 195 MB 电磁地图二进制；
- `results/` 下的实验图和回放结果；
- 重复封存快照。

因此从干净 clone 复现实验前，仍需确定地图和正式结果采用：

- Git LFS；
- GitHub Release；
- 外部数据包；
- 或单独的 artifact 存储。
