# R6-R8 外层 GA / EEAP-PSO 全适应度整改

日期：2026-12-06（Asia/Shanghai）

## 1. 对上一版 Cao 基线共用双地图 Q-aware MCO-A* 的说明

上一版实现的是“只替换外层任务搜索”的预算匹配基线：

```text
当前双地图 Q-aware MCO-A*
-> Cao EEAP-PSO
-> 当前 edge-hold 联合评价器
```

这样做的目的是隔离 GA 和 EEAP-PSO 两个任务分配/排序搜索器。因此它不应被命名为
“Cao 原论文完整 RM-HO 复现”，也不能用于隔离轨迹层贡献。

具体差异是：

- Cao 的 MCO-A* 状态为 `(x, y, discretized cumulative outage)`，使用 G2A
  无线电地图和最大通信中断时长约束生成任务点间轨迹/距离矩阵；
- 本项目的 `Q-aware MCO-A*` 是双地图评价器中的**服务不足回退路径**：
  先走当前基础路径，只有基础 G2A 上传服务不足时才尝试，并同时考虑 A2G
  上传、edge-hold、碰撞与联合可行性；
- 当前外层问题还是 U 架多机、每机固定六任务、edge-hold 调度，
  而 Cao 原文是单货运UAV多架次、装载/能量约束下的任务分配。

因此上一版只能称为“**共享当前双地图联合评价器的 Cao-inspired
budget-matched 外层搜索基线**”。若要声称“Cao 原方法复现”，必须另建其
G2A-only MCO-A* 路径矩阵、单机多架次DP划分及原文50粒子/100代设置；
不能把当前增强评价器直接冒名为原论文方法。

本轮按用户要求保留当前双地图 Q-aware MCO-A* 与 edge-hold，不重建物理模型，
重点整改外层搜索、评价和预算机制。

## 2. 现有 GA 源码核查

当前实现：`v59/optimizer.py`。

### 2.1 当前 GA 流程

```text
初始化24个唯一排列
-> 双地图代理计算所有染色体分数
-> 初始只选最多4个不同分区做完整评价
-> 每代从 proxy 排名池中选最多2个新分区评价
-> 失败普通候选最多触发3个 Phase-I local 评价
-> 若新 best 或每5代，对当前 best 生成最多4个等规模局部候选
-> 使用 proxy 精英做下一代 GA 繁殖
-> 60-call 共享预算耗尽即停止
```

### 2.2 父代选择口径

`next_generation()` 直接接收 `proxy_rows`，即父代选择使用的是 **500 m 双地图
粗代理**，不是完整联合能耗。

```text
父代 fitness = proxy_best_J
完整评价 energy_J 只用于更新 best/archive
```

因此“完整可行精英”主要保存在 archive 和全局 best 中，不直接按实际能耗参与
常规父代选择。

### 2.3 Inner Call 计数

一次 inner call 表示一次完整候选 partition 的联合评价：

- 双地图路径规划；
- 缓存/服务传播；
- edge-hold 调度；
- 避碰修复；
- 全约束检查和真实推进能耗计算。

以下均不单独计为 inner call：

- 一个 A* expansion；
- 一个运动 action；
- 一个 0.05 s 通信积分区间；
- 一个 GA 代数。

当前共享预算：

- 初始最多 4 次；
- 普通候选每代最多 2 次；
- Phase-I local 每次失败候选最多 3 次；
- 局部精炼每轮最多 4 个新候选；
- 总上限 60。

缓存命中不消耗 inner call。当前正式 GA 结果都在 60/60 处停止。

## 3. 现有 EEAP-PSO 源码核查

当前实现：`v59/cao_pso.py`。

### 3.1 PSO 粒子更新

- 50 粒子；
- 动态惯性权重；
- `p2` 按 `Rev(current)`、`pBest`、`gBest` 概率选择；
- 当前粒子与 `p2` 做 OX 交叉；
- 所有粒子根据代理代价更新 `pBest/gBest`；
- 实际只把每代 proxy 排名前 2 的候选送入完整评价。

### 3.2 pBest / gBest 初始化与更新

上一版中：

- `pBest/gBest` 初始由代理代价确定；
- 新粒子先按代理代价更新 `pBest/gBest`；
- 未进入真实评价的粒子仍可作为 `pBest` 或父代；
- 完整联合能耗只用于维护单独的 feasible best。

因此它们不完全等价于 Cao 原文中“全部粒子用真实适应度更新”的机制。

## 4. 新增 full-fitness generational mode

实现：`v59/full_fitness.py`、`v59/parallel_eval.py`、
`experiment/run_v59_full_fitness.py`。

### 4.1 共同原则

- 初始种群所有唯一染色体全部完整评价；
- 每代所有新染色体全部完整评价；
- 代理不参与硬性淘汰；
- GA 父代选择使用完整评价的 feasible-first 排序；
- PSO 的 pBest/gBest 只用完整评价结果更新；
- 精英保持不变时直接复用缓存；
- 只有精确有序 routes 相同且评价条件一致时才复用结果；
- 不交换 UAV 编号做缓存等价；
- 最大代数为主停止条件；
- 可设置完整评价资源保护阈值，但触发时标记为 budget truncated；
- 60-call top-k 模式继续保留，不覆盖任何旧结果。

### 4.2 完整适应度排序

```text
FEASIBLE
    : 可行优先，然后最小真实推进能耗
INFEASIBLE
    : 可行之后，优先有真实能耗且约束缺口较小者
NOT_FOUND / UNKNOWN
    : 排在最后
```

proxy 只在同一完整评价状态内部作最后 tie-break，不替代真实能耗。

### 4.3 GA

```text
全部初始个体完整评价
-> 可行优先排序
-> feasible archive / 精英
-> 按完整适应度锦标赛选择父代
-> OX + swap/inversion
-> 全部新子代完整评价
-> 对当前 best 做算子均衡局部搜索
-> 全部局部候选完整评价
-> feasible-first 更新下一代精英和种群
```

### 4.4 PSO

```text
全部初始粒子完整评价
-> 初始化 pBest/gBest
-> 动态惯性 + 第二父代选择 + OX
-> 全部新粒子完整评价
-> feasible-first 更新 pBest/gBest
-> gBest 变化或周期性 Nopt 时做 2-opt
-> 全部局部候选完整评价
-> 下一代
```

## 5. 计算效率整改

### 5.1 单次完整评价 profile

U=4 当前最优候选，优化前：

- 总耗时约 91.7 s；
- 扇区容量 profile 约 65.6 s；
- 其中大量时间来自对同一 action 分别计算 21 个扇区；
- 碰撞修复约 32.2 s；
- 基础/Q-aware 路径规划约14.7 s；
- edge-hold 调度约1.6 s。

### 5.2 已实施优化

新增 `fixed_sector_capacity_profiles_all()`：

- 对每个 action 只执行一次 segment/grid 几何切分；
- 一次查询全部21个扇区的 lower-bound SNR；
- 为每个扇区构造完全相同的0.05 s积分 profile；
- inner evaluator 和 collision repair 共享该 action 级 profile cache。

只读 profile 复测：

- 优化前：91.7 s；
- 优化后：25.8 s；
- 单线程加速约 3.55x；
- 结果状态和能耗不变。

### 5.3 并行

`v59/parallel_eval.py` 提供进程级批评价：

- 每个 worker 初始化一次地图/任务上下文；
- 同一代独立候选并行评价；
- 仅传回紧凑评价结果，避免序列化庞大 actions/route_results；
- 最终最佳解在父进程重新完整评价以生成完整证书。

## 6. 小规模验证计划

先进行 U=4:

- K=24；
- GA/PSO 使用同一共享初始池；
- population size=24；
- 5代；
- 局部候选4；
- PSO `N_opt=5`；
- 不设置60-call上限；
- 相同seed。

若5代耗时和收敛合理，再决定是否扩展到10、30、50或100代。

## 7. Inner-call 预算敏感性证据

在新增全种群模式前，先保留了 U=4、K=24 的既有 60/120/240-call 诊断：

| Inner-call 上限 | 实际调用 | 代数 | 历史最好能耗 (J) | makespan (s) | 停止原因 |
|---:|---:|---:|---:|---:|---|
| 60 | 60 | 11 | 281362.407820 | 438.652194 | `inner_budget_exhausted` |
| 120 | 120 | 23 | 281362.407820 | 438.652194 | `inner_budget_exhausted` |
| 240 | 156 | 30 | 281362.407820 | 438.652194 | `generation_budget_exhausted` |

因此，U=4 的停滞不能仅归因于 60-call 上限：预算翻倍仍停在同一个
初始化可行最好解，240 模式最终只用了 156 次调用便先碰到 30 代上限。
更直接的诊断对象应是候选生成、局部邻域和真实可行选择梯度。

这些历史文件未被覆盖，仍位于原 `results/v59_diagnostics/` 目录。

## 8. U=4 十代全种群对照

### 8.1 公平设置

- K=24，U=4，每机固定6任务；
- population / particle count = 24；
- 同一 `seed=20261204`；
- 同一个 24 染色体初始池，SHA-256 均为
  `a17c9eca7ed90b34692f6bae2e94a35687c64767770dc594583cdce1acf2b110`；
- GA 与 PSO 的局部精炼周期统一为5代，并保留“发现新全局最好解即触发局部精炼”；
- 每轮局部候选4个；
- 不设60-call截断，主停止条件为10代；
- 每个候选均由当前 edge-hold 联合评价器完整评价。

停止规则是：

```text
默认：完成指定代数 -> termination_reason=generation_limit
可选资源保护：某一整批完整评价仍可由剩余 guard 容纳时继续；
              代末达到/超过 guard -> full_evaluation_guard_exhausted
```

当前全种群模式没有隐式停滞早停；60-call 模式和全种群模式不要混用停止原因。

首次5代 PSO 试跑中历史最好仍为 `281362.407820 J`；随后按同一规则扩展到10代。

### 8.2 十代结果

| 方法 | 完整评价 | 缓存命中 | 执行可行率 | 最好解代数/来源 | 最好能耗 (J) | makespan (s) | 实际墙钟 (s) |
|---|---:|---:|---:|---|---:|---:|---:|
| GA | 256 | 0 | 48.8% | gen 9 / offspring | 281290.964726 | 437.389288 | 1250.7 |
| PSO | 168 | 104 | 29.2% | gen 10 / 2-opt | 281290.964726 | 437.389288 | 1052.0 |

相对旧60-call最好解 `281362.407820 J`，两种方法最终都只降低
`71.443095 J`，即 `0.0254%`。GA 在第8代前没有改进，第9代由全种群交叉
一次命中当前最好解；第9、10代共8个局部候选均未进一步改进。PSO 在第10代
周期性2-opt中命中同一最好解。不能据此宣称算法已经收敛到全局最优。

最终解通过 `g2a / separation / upload / deadline / battery` 全部检查，
服务缺口为0，最大连续期望中断为 `3.4165 s`（约束上限 `5 s`），
最小机间安全距离为 `10.6066 m`。

### 8.3 日志与统计

| 指标 | GA | PSO |
|---|---:|---:|
| FEASIBLE / NOT_FOUND / INFEASIBLE（执行评价） | 125 / 75 / 56 | 49 / 91 / 28 |
| 基础 A* 调用 | 6337 | 3492 |
| Q-aware A* attempt / success | 0 / 0 | 0 / 0 |
| edge-hold 调度调用 | 181 | 77 |
| 碰撞修复尝试 | 2272 | 1188 |
| 局部候选尝试 / 接受 | 12 / 0 | 8 / 1 |
| 代理-真实 Spearman | 0.936 | 0.968 |
| Kendall tau | 0.783 | 0.859 |
| Top-1 agreement | 72.7% | 90.0% |
| Top-2 recall | 90.9% | 90.0% |
| Top-4 recall | 90.9% | 100% |
| 真实最好解的代理排名 | 2 | 1 |

PSO 的粒子重复率从初始化0%逐渐升至最高20.8%（19/24唯一），最终代
12.5%；104次缓存命中主要来自这种有序 routes 完全重复。GA 通过强制生成
未见子代，各代均保持24/24唯一种群。低可行率、较高 NOT_FOUND 比例和
重复粒子是 PSO 有效搜索能力下降的直接证据。

逐候选日志：

- `results/v59_full_fitness/20261206_u4_n24_g10/ga_uniform_local_period/`
  - `*_events.jsonl`：实时逐候选记录；
  - `*_candidates.csv`：proxy、真实能耗、状态、失败原因、累计完整评价编号、
    来源、A* / Q-aware / edge-hold / 修复统计和角色标记；
  - `*_history.csv`：逐代汇总。
- `results/v59_full_fitness/20261206_u4_n24_g10/pso/`：同上。
- `results/v59_full_fitness/20261206_u4_n24_g10/analysis_uniform/`：
  排名一致性、逐代可行率/重复率/局部接受、最优解来源和曲线源数据。

`Q-aware A* attempts=0` 表示该 U=4 样本的基础 G2A 路径已满足上传服务需求，
服务回退路径未被触发；模块已接入并计数，不代表未接入。

### 8.4 计算开销

完整评价的候选级平均耗时：

- GA：18.08 s，median 18.51 s，p95 25.26 s；
- PSO：22.01 s，median 22.40 s，p95 34.71 s。

并行 worker 内各阶段 CPU 时间占比：

- GA：planning 73.3%，collision repair 23.5%，edge-hold 3.3%；
- PSO：planning 81.0%，collision repair 16.9%，edge-hold 2.2%。

主要瓶颈仍是基础/Q-aware 路径规划，其次是碰撞修复。wall-clock 包含并行调度和
当时机器负载，不应作为独立加速 benchmark。action 级 all-sector profile
缓存将同一 U=4 最优候选的单线程完整评价从约91.7 s降到25.8 s，且状态与能耗不变。

### 8.5 曲线

`analysis_uniform/v59_u4_full_fitness_generational.{png,pdf,svg,tiff}` 同时给出：

- 历史最好可行能耗 vs GA generation；
- 历史最好可行能耗 vs 累计完整适应度评价次数（精确 improvement event）；
- 历史最好可行能耗 vs 观测 wall-clock time。

图源数据、provenance、panel-alignment、PDF text audit 和 collision audit
均保存在同一目录。

## 9. 停滞原因判断

1. **不是“只差更多 inner calls”这么简单。** 60→120→240 的旧模式最好解完全
   不变；全种群10代也只改善0.0254%。
2. **真实可行选择梯度稀疏。** PSO 执行评价可行率29.2%，NOT_FOUND占54.2%；
   GA 可行率48.8%，仍有大量失败候选。可行精英存在，但高质量邻居少。
3. **候选生成缺少通向 incumbent 邻域的结构化桥梁。** 大量子代能耗落在
   300–450 kJ，和281.3 kJ incumbent 差距巨大；随机 OX/swap/inversion 很少生成
   同时满足分离、上传和能耗约束的近邻。
4. **局部精炼覆盖窄。** 10代共12个GA局部候选、8个PSO 2-opt候选；仅PSO的
   1个局部候选被接受。当前每轮4个候选远少于“遍历或充分覆盖有用邻域”。
5. **PSO 种群多样性退化。** 重复率最高20.8%，缓存命中104次；虽然节约了
   计算，但也意味着有效粒子数下降。
6. **代理排名本身不是主因。** Spearman 0.936/0.968，Top-2 recall约90%；
   粗代理能够排序，但候选本身质量不足。全评价模式已不再用Top-2硬淘汰。
7. **配置语义未完全落实。** 旧GA配置中的8代停滞阈值未接入停止逻辑；
   实际停止只有 inner budget 或 generation limit。随机移民只在代理最好值
   连续2代不变时触发，真实可行精英不是常规父代；这些都需要在后续GA整改中
   明确，而不能假装已实现。

## 10. 决策与下一步

本轮不直接把全种群模式扩到50或100代。10代已经消耗约17.5–20.8分钟/方法，
而问题首先表现为“每代产生不了足够好的真实可行近邻”，继续堆代数的信息增益低。

建议下一阶段按以下顺序做：

1. 保留当前10代结果作为全种群诊断基线；
2. 增加停滞触发的结构化移民：可行 archive 解、proxy 高多样解和定向任务交换解；
3. 将局部精炼改为分批枚举/beam 覆盖，而不是每轮固定随机4个；
4. 在真实可行精英上按完整能耗做交叉，并记录父代来源和实际后代贡献；
5. 单独增加 50-particle / 100-iteration 的 Cao 参数尺度实验，只作为计算尺度
   对照，不把它与当前24/10结果混称为收敛结论；
6. 在候选质量改善后，再决定是否跑30代；100代不应先于上述整改启动。

本阶段没有修改物理模型、电磁地图、任务实例、每机六任务、edge-hold 协议或
总推进能耗最小化目标；旧60-call正式结果和旧 Cao-inspired 基线均未覆盖。

