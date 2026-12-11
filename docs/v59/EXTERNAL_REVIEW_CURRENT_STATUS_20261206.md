# MultiUAV 外层优化整改现状与审核材料

> 后续更新：Cao 原生 G2A MCO-A* 与 EEAP-PSO 已另行实现，见
> `docs/v59/R10_AUDIT_RESPONSE_AND_NATIVE_CAO.md`。本文保留为 R6-R10
> 审核前的全种群诊断记录。

日期：2026-12-06  
范围：GA、EEAP-PSO、完整适应度评价、U=4 小规模验证  
状态：源码核查和小规模诊断已完成；正式 30/50/100 代参数尚未确定

## 1. 审核摘要

本轮在不修改物理模型、电磁地图、任务实例、每机六任务约束、edge-hold
通信协议和总推进能耗最小化目标的前提下，完成了以下工作：

1. 核查原 GA 和 Cao-inspired EEAP-PSO 的评价、选择、精英、局部搜索、
   停滞和预算机制；
2. 新增“全种群逐代完整适应度”模式，使初始个体和每代新个体都经过完整的
   路径、通信、碰撞和可行性评价；
3. 对地图查询和历史容量 profile 做复用优化，并加入进程级并行评价；
4. 在 U=4、K=24、24 个体、10 代条件下完成 GA/PSO 公平短跑；
5. 保留旧 60-call 正式结果和历史结果，没有覆盖原实验文件；
6. 生成逐候选、逐代、代理相关性、耗时、A* 触发和收敛曲线等审计材料。

当前最重要的结论是：

- U=4 的停滞不能只归因于 60-call 上限。旧 GA 在 60、120、240 inner
  calls 下都停在同一个最好能耗 `281362.407820 J`；
- 全种群 GA 和 PSO 在 10 代内都只改善至 `281290.964726 J`，相对旧结果
  仅降低 `0.0254%`；
- 代理排序与真实可行能耗的相关性较高，候选生成质量、有效可行选择梯度和
  局部邻域覆盖不足，是比 proxy 排名更直接的问题；
- 当前 10 代结果不能解释为收敛到全局最优。

## 2. 上一版 Cao 基线的性质与命名问题

上一版基线使用当前双地图 Q-aware MCO-A*，而不是 Cao 原文 MCO-A*。
其实际流程为：

```text
当前双地图 Q-aware MCO-A*
    -> Cao-inspired EEAP-PSO
    -> 当前 edge-hold 联合评价器
```

该实现的目的不是完整复现 Cao RM-HO，而是固定当前下游模型，只替换外层任务
分配/排序搜索器，以隔离比较 GA 与 EEAP-PSO。因此它可以作为外层搜索消融，
但不能作为“Cao 原方法完整复现”或“原始轨迹层贡献”的依据。

两者存在实质性差异：

- Cao 的 MCO-A* 使用 G2A 无线电地图，其状态包含
  `(x, y, discretized cumulative outage duration)`，并以最大通信中断时间
  为约束生成任务点间轨迹；
- 当前 Q-aware MCO-A* 是双地图联合评价器中的服务不足回退路径：先执行基础
  G2A 路径，只有基础路径无法完成上传服务时，才尝试考虑 A2G 上传、
  edge-hold、碰撞与联合可行性的路径；
- Cao 原文是单货运 UAV、多架次、装载和能量约束的任务分配；
- 当前问题是多 UAV、每机固定六任务、共享带宽和 edge-hold 调度。

因此上一版准确的名称应为：

> 共享当前双地图联合评价器的 Cao-inspired budget-matched 外层搜索基线

若需要“Cao 原方法复现”，必须另建 G2A-only MCO-A* 路径矩阵、单机多架次
DP 划分，并采用原文的 50 粒子、100 代和 `Nopt=20` 设置，不能直接复用当前
Q-aware 回退路径并称为原论文方法。

## 3. 旧 GA 与 PSO 源码核查

### 3.1 旧 GA

旧实现的主要机制为：

- 24 个初始排列先计算双地图粗代理；
- 初始最多选择 4 个候选做完整评价；
- 普通每代最多选择 2 个候选做完整评价；
- 父代选择使用 proxy cost，而不是真实联合能耗；
- proxy 精英用于下一代繁殖；
- 完整可行 best 和 archive 用于保存结果及触发局部精炼；
- archive 通常不直接作为普通父代；
- proxy 最好值连续 2 代不变时注入 archive/random immigrants；
- 所有初始、普通、Phase-I 修复和局部完整评价共享 60-call 预算。

因此，旧 GA 的真实可行精英没有充分参与常规繁殖，完整评价结果主要用于更新
best/archive，而不是直接驱动父代选择。

### 3.2 旧 Cao-inspired PSO

旧实现的主要机制为：

- 名义上使用 Cao 的 50 粒子、100 代、`Nopt=20` 等参数；
- pBest 和 gBest 初始由 proxy cost 确定；
- 新粒子首先按 proxy cost 更新 pBest/gBest；
- 每代只选择 proxy 排名前若干候选进入完整评价；
- 尚未执行完整评价的粒子仍可能成为 pBest 或下一次交叉父代；
- 完整联合能耗主要维护单独的 feasible best，而不是驱动 pBest/gBest。

这不同于 Cao 原文“所有粒子计算当前总能耗并更新 pBest/gBest”的机制。

### 3.3 Inner-call 计数和实际停止

一次 inner call 表示一个完整候选 partition 的联合评价，包括：

- 双地图路径规划；
- 服务传播；
- edge-hold 调度；
- 碰撞修复；
- 全约束检查；
- 推进能耗计算。

A* expansion、一个运动 action、一个通信积分区间和一个 GA 代数均不单独计数。
有序 routes 完全相同的缓存命中不消耗新的 inner call。

旧实现中：

- 60-call 总预算会提前截断正常 GA/PSO 迭代；
- 配置中的 8 代停滞阈值没有接入实际停止逻辑；
- 实际停止原因主要是 `inner_budget_exhausted` 或
  `generation_budget_exhausted`；
- proxy 停滞会触发移民，但真实 best 停滞计数器不负责停止算法。

## 4. 新增全种群完整适应度模式

核心实现位于：

```text
v59/full_fitness.py
v59/parallel_eval.py
experiment/run_v59_full_fitness.py
experiment/analyze_v59_full_fitness.py
plots/plot_v59_full_fitness.py
```

### 4.1 共同规则

- 所有不同的初始 chromosome/particle 均完整评价；
- 每代所有新 chromosome/particle 均完整评价；
- proxy 仅用于初始化、tie-break 和辅助排序；
- 不再使用 proxy Top-2/Top-4 作为硬性淘汰门槛；
- 只有有序 routes 完全相同且评价条件一致时才复用缓存；
- 不通过交换 UAV 编号制造缓存等价；
- `NOT_FOUND` 不解释为数学不可行；
- 最大代数是主要停止条件；
- 可选完整评价资源 guard 触发时明确标记为
  `full_evaluation_guard_exhausted`。

### 4.2 GA

- 按 feasible-first 的真实能耗对完整评价结果排序；
- 使用真实可行精英构造下一代；
- 对完整评价种群做锦标赛父代选择；
- 使用 OX、swap/inversion 和固定等规模解码；
- 新最好解或每 5 代触发一次局部精炼；
- 所有局部候选继续执行完整评价。

### 4.3 PSO

- 全部粒子完成初始完整评价后才初始化 pBest/gBest；
- 每代全部新粒子均完整评价；
- pBest/gBest 只根据完整评价结果更新；
- 保留 Cao 的动态惯性权重、第二父代选择和 OX 交叉；
- 新 gBest 或周期 `Nopt` 触发 2-opt；
- 2-opt 候选和普通粒子均执行完整评价。

### 4.4 计算效率优化

新增 action 级 all-sector 容量 profile 缓存，使同一 action 的几何切分和
21 个扇区查询只执行一次，供 inner evaluator 和 collision repair 共享。

同一 U=4 最优候选的单线程完整评价时间从约 `91.7 s` 降至 `25.8 s`，
评价状态和能耗保持不变。

并行评价使用 4 个 worker；每个 worker 初始化一次地图和场景上下文，只向主进程
传回紧凑结果。最终最好解仍在主进程重新完整评价，以生成完整证书。

## 5. U=4 小规模实验

### 5.1 设置

- U=4；
- K=24；
- 每机固定 6 任务；
- population/particle count = 24；
- generations = 10；
- 相同 seed：`20261204`；
- GA/PSO 使用完全相同的初始池；
- 初始池 SHA-256 均为
  `a17c9eca7ed90b34692f6bae2e94a35687c64767770dc594583cdce1acf2b110`；
- GA/PSO 局部精炼周期统一为 5 代；
- 每轮局部候选 4 个；
- 不设置 60-call 截断；
- 每个候选均经当前 edge-hold 联合评价器完整评价。

首次 5 代 PSO 试跑没有改善历史最好解，因此扩展到 10 代。此前 GA 每代局部、
PSO `Nopt=5` 的不公平实验保留为历史文件，但不进入最终公平比较。

### 5.2 Inner-call 预算敏感性

在切换到全种群模式前，U=4 的旧模式结果为：

| Inner-call 上限 | 实际调用 | 代数 | 历史最好能耗 | Makespan | 停止原因 |
|---:|---:|---:|---:|---:|---|
| 60 | 60 | 11 | 281362.407820 J | 438.652194 s | `inner_budget_exhausted` |
| 120 | 120 | 23 | 281362.407820 J | 438.652194 s | `inner_budget_exhausted` |
| 240 | 156 | 30 | 281362.407820 J | 438.652194 s | `generation_budget_exhausted` |

60→120→240 没有改善，且 240 模式在代数上限 30 时只消耗了 156 次 inner calls。
这说明 U=4 的核心限制不是单纯预算不足。

### 5.3 十代全种群结果

| 方法 | 完整评价 | 缓存命中 | 执行可行率 | 最好解来源 | 最好能耗 | Makespan | Wall time | 停止原因 |
|---|---:|---:|---:|---|---:|---:|---:|---|
| GA | 256 | 0 | 48.8% | gen 9 / offspring | 281290.964726 J | 437.389288 s | 1250.7 s | `generation_limit` |
| PSO | 168 | 104 | 29.2% | gen 10 / 2-opt | 281290.964726 J | 437.389288 s | 1052.0 s | `generation_limit` |

两种方法最终找到同一解。相对旧 60-call 最好解只降低：

```text
71.443095 J = 0.0254%
```

GA 在第 8 代前没有改进，第 9 代由全种群交叉首次找到当前最好解；第 9、10 代
共 8 个 GA 局部候选均未改进。PSO 在第 10 代周期性 2-opt 中找到同一最好解。
因此 10 代数据不能说明算法已经收敛到全局最优。

最终解满足：

- `g2a = true`
- `separation = true`
- `upload = true`
- `deadline = true`
- `battery = true`
- 服务缺口 = `0 bit`
- 最大连续期望中断 = `3.4165 s`，约束上限为 `5 s`
- 最小机间安全距离 = `10.6066 m`

Wall time 是实际端到端观测值，受并行调度和当时机器负载影响，不作为独立加速
benchmark。

## 6. 候选日志、排序和搜索行为

### 6.1 真实评价状态统计

| 指标 | GA | PSO |
|---|---:|---:|
| 执行评价 `FEASIBLE / NOT_FOUND / INFEASIBLE` | 125 / 75 / 56 | 49 / 91 / 28 |
| 基础 A* 调用 | 6337 | 3492 |
| Q-aware A* attempt / success | 0 / 0 | 0 / 0 |
| edge-hold 调度调用 | 181 | 77 |
| 碰撞修复尝试 | 2272 | 1188 |
| 局部候选尝试 / 接受 | 12 / 0 | 8 / 1 |

`Q-aware A* attempts=0` 表示该 U=4 样本的基础 G2A 路径已经满足上传服务需求，
服务回退路径没有被触发。模块已接入并计数，不代表没有接入。

### 6.2 粗代理与真实可行能耗的一致性

该统计使用已经执行完整评价且可行的候选，逐代计算 proxy 排序与真实能耗排序的
一致性：

| 指标 | GA | PSO |
|---|---:|---:|
| Spearman | 0.936 | 0.968 |
| Kendall tau | 0.783 | 0.859 |
| Top-1 agreement | 72.7% | 90.0% |
| Top-2 recall | 90.9% | 90.0% |
| Top-4 recall | 90.9% | 100.0% |
| 真实最好解的 proxy 排名 | 2 | 1 |

代理排序整体质量较高，因此“双地图粗代理完全失效”不是当前停滞的主要解释。
更可能的问题是候选生成器产生的候选本身离当前最好解较远。

### 6.3 种群多样性

- GA 强制生成当前种群中未见的新子代，各代均为 `24/24` 唯一，重复率为 0%；
- PSO 粒子重复率从初始化 0% 上升到最高 20.8%（19/24 唯一），最终代
  12.5%；
- PSO 的 104 次缓存命中主要来自有序 routes 完全重复；
- PSO 的缓存节约了评价开销，但有效粒子数也下降。

### 6.4 完整评价耗时

| 方法 | Mean | Median | p95 |
|---|---:|---:|---:|
| GA | 18.08 s | 18.51 s | 25.26 s |
| PSO | 22.01 s | 22.40 s | 34.71 s |

并行 worker 内阶段 CPU 时间占比：

| 方法 | Planning | Collision repair | Edge-hold |
|---|---:|---:|---:|
| GA | 73.3% | 23.5% | 3.3% |
| PSO | 81.0% | 16.9% | 2.2% |

主要耗时仍是基础/Q-aware 路径规划，其次是碰撞修复。

## 7. 当前对停滞原因的判断

1. **不是单纯 inner-call 预算不足。**
   60、120、240 次旧模式都停在同一个解；全种群 10 代也只改善 0.0254%。

2. **真实可行选择梯度稀疏。**
   PSO 执行评价可行率只有 29.2%，NOT_FOUND 占 54.2%；GA 可行率为 48.8%。
   虽然存在可行精英，但高质量可行邻居很少。

3. **候选生成缺少通向 incumbent 的结构化邻域。**
   大量子代能耗在 300–450 kJ，而 incumbent 约 281.3 kJ。随机 OX、
   swap 和 inversion 很少同时满足分离、上传、时延和低能耗要求。

4. **局部精炼覆盖窄。**
   GA 10 代只有 12 个局部候选、0 个接受；PSO 只有 8 个 2-opt 候选、
   1 个接受。每轮固定 4 个候选不足以充分覆盖有用的等规模邻域。

5. **PSO 有效多样性下降。**
   重复 routes 使 104 次评价可由缓存复用，从计算角度有利，但有效粒子数下降，
   可能限制 pBest/gBest 的持续搜索。

6. **proxy 不是主要瓶颈。**
   Spearman 和 Top-2 recall 较高，proxy 可以用于辅助排序，但无法代替一个能够
   产生低能耗真实可行候选的邻域算子。

7. **旧配置语义没有完全落实。**
   8 代停滞阈值未接入停止，archive 和真实可行精英未充分进入旧 GA 常规繁殖。
   新全种群 GA 已改为真实能耗父代和精英，但停滞移民机制尚未加入。

## 8. 建议的后续整改方向

建议按以下顺序进行，而不是先盲目扩展到 100 代。

### P0：改善候选生成和停滞后的多样性

1. 从真实可行 archive 直接注入父代/移民，而不是只在 proxy 停滞时间接使用；
2. 构造基于完整能耗精英的定向交叉，例如交换完整 route、交换连续任务段、
   对高能耗 route 做跨机任务重分配；
3. proxy 停滞或真实 best 停滞时，注入以下三类移民：
   - 可行低能耗 archive；
   - proxy 排名靠前但与当前种群 Jaccard 距离较大的解；
   - 定向任务交换/relocate 生成的近邻解。

### P0：扩大局部精炼覆盖

将每轮固定随机 4 个候选改为：

- 完整枚举一小类有用 2-opt 邻域；
- 对邻域先按 proxy 排序，再评价若干个不同拓扑的候选；
- 或使用 beam 保留多个结构不同的局部方向。

### P1：明确 PSO 记忆更新规则

建议审核是否应让 2-opt 改进后的 gBest 同时更新对应粒子的 pBest，而不是只维护
全局 gBest。

### P1：候选质量改善后做 30 代实验

在至少完成上述 P0 改动后，再运行 30 代。当前不建议直接跑 50/100 代。

### P2：单独开展 Cao 参数尺度实验

如需严格对照原文，应单独实现 G2A-only MCO-A*、单机多架次 DP 和
50 粒子/100 代/Nopt=20。该实验不应与当前 24/10 多 UAV 全种群诊断混合解释。

## 9. 请 GPT 重点审核的问题

1. `FEASIBLE > INFEASIBLE > NOT_FOUND > UNKNOWN` 的完整适应度排序是否符合
   当前多约束任务语义？
2. GA 强制子代唯一、PSO 允许粒子重复，是否构成需要控制或解释的公平性差异？
3. PSO 的 2-opt 最优解目前主要写入 gBest；是否应同步更新对应 pBest？
4. 每轮 4 个局部候选是否过少？应改为完整 2-opt 枚举、随机子集还是 beam？
5. 是否应让真实可行 archive 直接参与常规父代选择，还是仅作为停滞移民？
6. 在候选生成质量未改善前，是否有必要开展 30 代或 50 粒子实验？
7. 当前把“全种群完整评价”解释为外层候选都经当前联合评价器评价，而不解释为
   内层轨迹/通信求全局最优，是否表述严谨？

## 10. 证据文件与复现材料

### 文档

```text
docs/v59/R6_R8_OUTER_SEARCH_REVIEW_AND_IMPLEMENTATION.md
docs/v59/EXTERNAL_REVIEW_CURRENT_STATUS_20261206.md
```

### 全种群实现

```text
v59/full_fitness.py
v59/parallel_eval.py
experiment/run_v59_full_fitness.py
experiment/analyze_v59_full_fitness.py
plots/plot_v59_full_fitness.py
tests/test_v59_full_fitness.py
```

### U=4 实验与分析

```text
results/v59_full_fitness/20261206_u4_n24_g10/ga_uniform_local_period/
results/v59_full_fitness/20261206_u4_n24_g10/pso/
results/v59_full_fitness/20261206_u4_n24_g10/analysis_uniform/
```

分析目录包含：

- 逐代 Markdown、CSV 和 JSON 汇总；
- GA/PSO 逐候选评价 CSV 和 JSONL；
- proxy–真实能耗排序一致性；
- 历史最好可行能耗三联图；
- 图源数据；
- provenance；
- panel alignment JSON/SVG；
- PDF 字体和碰撞审计结果。

### 保留的历史结果

```text
results/v59_baseline/20261205_cao_eeap_pso/
results/v59_diagnostics/20261205_u4_budget_060/
results/v59_diagnostics/20261205_u4_budget_120/
results/v59_diagnostics/20261205_u4_budget_240/
```

旧 60-call 结果、旧 Cao-inspired 基线和非公平局部周期实验均未覆盖。

## 11. 验证状态

- 全量测试：`631 passed`；
- Nature-figure source preflight：21 pass，0 warn，0 fail；
- 三面板 alignment：`PASS`；
- PDF 最小字体：5.8 pt，满足 5 pt 下限；
- PDF 碰撞审计：0 fail，0 warn；
- 原 60-call 与历史实验文件保留；
- 未修改物理模型、地图、任务数据、每机六任务约束、edge-hold 协议或目标函数。
