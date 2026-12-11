# Gate C：Q-aware full-fitness GA 分层优化诊断

日期：2026-12-11  
范围：U=4、K=24 的单 seed 诊断实验  
状态：完成 5 代 full-fitness GA；得到可行解，但第 0 代后无进一步改善

## 1. 实验结论

本轮已验证新版 Proposed 主入口使用
`qaware_resource_mcoa` 完成全种群完整适应度评价。GA 的父代选择、精英更新、
局部精炼和最终 certificate 均使用实际联合可行性及实际推进能耗。

正式诊断结果：

| 指标 | 结果 |
|---|---:|
| 最终状态 | FEASIBLE |
| 历史最好可行能耗 | 213598.330 J |
| Makespan | 323.619 s |
| 完整适应度评价 | 138 |
| 缓存命中 | 0 |
| 可行候选 | 19 / 138（13.768%） |
| 局部候选尝试 / 接受 | 4 / 0 |
| Level 2 触发 / 成功 / 失败 | 0 / 0 / 0 |
| 通信缺口反馈触发 / 重评 | 0 / 0 |
| 峰值缓存 | 299.641 MB |
| 缓存上限 | 500 MB |
| 实际总上传量 | 4574 MB |
| 有效上传时间（跨 UAV 求和） | 487.116 s |
| 平均有效上传速率 | 9.390 MB/s |
| 规划必要服务量 | 725.917 MB |
| 聚合通信服务余量 | 3848.083 MB |
| 搜索 wall time | 1215.446 s |
| 最终 certificate 时间 | 39.415 s |
| 搜索 + certificate 观测下界 | 1254.861 s |

结论必须如实表述为：

```text
full-fitness Q-aware GA 能正常完成全部 24 个不同初始候选及后续种群的
完整评价，并在第 0 代找到一个全约束可行解；但 5 代内历史最好值没有再下降。
```

当前结果不能表述为“已收敛”。

## 2. 正式实验配置

| 参数 | 值 |
|---|---|
| UAV 数 `U` | 4 |
| 任务数 `K` | 24 |
| 种群规模 | 24 |
| GA generation | 5 |
| 初始候选数 | 24 |
| 局部候选数 | 4 |
| 局部周期 | 5 |
| 并行 worker | 6 |
| seed | 20261204 |
| planner mode | `qaware_resource_mcoa` |
| Level 2 | enabled |
| full-evaluation guard | disabled |
| 60-call 上限 | disabled |
| Top-4 / Top-2 硬筛选 | disabled |
| 终止原因 | `generation_limit` |

运行目录：

```text
results/v59_gate_c/20261211_u4_n24_g5_qaware_v4/
```

## 3. 新版内核接入审计

普通初始化候选、offspring、并行评价、局部精炼和最终 best certificate
均由 `ParallelJointEvaluator(planner_mode="qaware_resource_mcoa")` 或等价
Q-aware worker 执行。

对 138 条日志的规划计数器检查：

```text
base_astar_calls > 0         : 0 candidates
cao_mcoa_calls > 0           : 0 candidates
resource_mcoa_calls > 0      : 0 candidates
qaware_resource_mcoa_calls>0 : 80 candidates
```

其余 58 条为在第一架 UAV 的未完成 Q-aware leg 上提前返回 `NOT_FOUND`；
其失败文本均为 `Q-aware leg ...` 或 `Q-aware return leg ...`，且旧
Risk A*、Cao MCO-A*、G2A-only Resource MCO-A* 计数器均为 0。因此没有
旧 `service_aware` 或 Risk A* 混入本次正式实验。

4 个局部候选均调用 Q-aware：

| 状态 | 能耗 J | Q-aware calls | Q-aware expansions | Level 2 triggers |
|---|---:|---:|---:|---:|
| FEASIBLE | 213957.071 | 28 | 41013 | 0 |
| FEASIBLE | 234761.401 | 28 | 52148 | 0 |
| NOT_FOUND | - | 7 | 12015 | 0 |
| NOT_FOUND | - | 7 | 12015 | 0 |

## 4. 逐代结果

| Gen | 新完整评价 | 可行/评价 | 不同候选 | 最优可行能耗 J | Level 2 触发候选 | 反馈重评 | 峰值缓存 bits |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 24 | 4/24 | 24 | 213598.330 | 0 | 0 | 2383772876.390 |
| 1 | 22 | 2/22 | 22 | 213598.330 | 0 | 0 | 2383772876.390 |
| 2 | 22 | 2/22 | 22 | 213598.330 | 0 | 0 | 2383772876.390 |
| 3 | 22 | 3/22 | 22 | 213598.330 | 0 | 0 | 2383772876.390 |
| 4 | 22 | 4/22 | 22 | 213598.330 | 0 | 0 | 2397128227.500 |
| 5 | 26 | 4/26 | 26 | 213598.330 | 0 | 0 | 2397128227.500 |

第 5 代额外 4 条是局部候选，因此总评价数为：

```text
24 + 22 + 22 + 22 + 22 + 26 = 138
```

每代 `unique_evaluated_candidates` 等于该代新完整评价数，未发现重复候选。
最终种群仍有 24 个不同染色体；平均 pairwise genome distance 从
0.9579 降到 0.8051，尚未出现染色体完全塌缩。

## 5. GA 选择、精英与局部精炼

`fitness_key` 为可行优先的字典序：

```text
FEASIBLE: (0, actual_propulsion_energy_J, deterministic_tiebreak)
INFEASIBLE: (1, ...)
NOT_FOUND: (2, service_deficit_bits, deterministic_tiebreak)
```

因此父代和精英排序不以 proxy score 为主，proxy 只在完整评价后的确定性
tie-break 中使用。

实际参与：

| 项目 | 数量 |
|---|---:|
| 可行候选总数 | 19 |
| 可行候选被选作父代 | 13 |
| 可行候选进入精英 | 2 |
| 局部候选尝试 | 4 |
| 局部候选被接受为全局改善 | 0 |

第 0 代的 4 个可行初始解全部参与父代选择；初始最好解 213598.330 J
进入精英和 gBest。第 5 代局部最好候选为 213957.071 J，仍比全局最好值
高 358.741 J，因此 `local_accepted=0` 是正确的可行优先比较结果。

这说明可行精英没有只存入 archive：它们实际进入 tournament、GA 繁殖和
精英保留。未产生改善的原因不是“可行解未参与进化”。

## 6. 失败原因与“不可行”口径

119 个非可行候选全部记录为 `NOT_FOUND`，不是 `INFEASIBLE`。

| 失败分类 | 数量 | 出现代数 |
|---|---:|---|
| Q-aware expansion budget exhausted | 112 | 0–5 |
| Q-aware per-node label cap exceeded | 7 | 0,2,3,4,5 |
| 固定见证数学不可行 | 0 | — |

本轮每个 Q-aware leg 使用：

```text
max_expansions = 10000
max_labels_per_node = 128
```

因此当前高失败率首先是 Q-aware 搜索预算不足或不完整，而不是物理任务不可行。
按 R16 要求，这些记录必须保持 `NOT_FOUND/UNKNOWN` 语义。

直接后果是：

- 每代只有 2–4 个候选能形成完整联合证书；
- 父代池虽被真实能耗排序，但可行样本数量很少；
- 5 代 GA 的有效选择压力仍然受 Q-aware 搜索召回率限制。

这不是初始化质量被降低，也不是为了曲线好看而筛除难候选。

## 7. Level 2 与通信缺口反馈

真实 U=4 任务的 Level 1 路径已经满足 A2G 服务需求，因此：

```text
Level 2 trigger candidates = 0
Level 2 successes = 0
Level 2 failures = 0
feedback trigger candidates = 0
feedback replans = 0
```

这是正确的短路，不应人为触发 Level 2 或反馈重试。

反馈机制的验收证据不是真实 U4 触发次数，而是
`tests/test_v59_qaware_feedback.py` 的 6 项测试，其中端到端合成用例覆盖：

```text
首轮 Q-aware Level 2 路径
→ 实际联合调度产生 20 MB terminal Q 缺口
→ 反馈增加对应 UAV 服务余量
→ 第二轮选择不同且更长的 Q-aware 路径
→ 重新联合调度后全部 checks=true
```

测试同时覆盖中间采集缓存溢出检测，结果：

```text
6 passed
```

## 8. 最终通信与缓存结果

最终最优解：

| UAV | 任务顺序 | 能耗 J | 结束时间 s | G2A 最大 Theta s | 峰值缓存 MB | 上传 MB | 终态 Q MB | 扇区切换 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 9,7,22,8,16,23 | 57701.294 | 323.619 | 4.901 | 297.972 | 1276.000 | 0 | 8 |
| 1 | 10,12,24,11,18,17 | 57572.964 | 322.899 | 2.967 | 243.000 | 1066.000 | 0 | 4 |
| 2 | 14,15,6,21,5,3 | 49360.753 | 276.841 | 4.643 | 241.000 | 880.000 | 0 | 6 |
| 3 | 20,19,1,13,2,4 | 48963.320 | 274.612 | 4.984 | 287.000 | 1352.000 | 0 | 3 |

合计：

- 峰值缓存 299.641 MB < 500 MB；
- 实际上传 4574.000 MB；
- 有效上传时间 487.116 s，平均有效上传速率 9.390 MB/s；
- 规划必要服务 725.917 MB；
- 聚合预测服务余量 3848.083 MB；
- 四架 UAV 终态 Q 均为 0；
- 通信调度模式为 `asynchronous action-aligned edge-hold`；
- 独占预约 `exclusive_reservations=true`；
- multistart trial 为 0；
- 各机 connection/release 数为 `5/5, 6/6, 6/6, 5/5`；
- action 积分步长 0.05 s，速率采用保守地图单元下界；
- `planning_service_feasible=true`。

## 9. 最终全约束 certificate

| 检查 | 结果 | 观测值 |
|---|---|---|
| G2A | PASS | 最大 Theta 4.984 s < 5 s |
| Separation | PASS | 最小间距 14.395 m > 10 m |
| Upload | PASS | 四机终态 Q=0 |
| Deadline | PASS | makespan 323.619 s < 1000 s |
| Battery | PASS | 每架能耗均低于 500 kJ；总计 213598.330 J |

最终 best certificate 重新运行：

```text
planner_mode = qaware_resource_mcoa
qaware_resource_mcoa_calls = 28
qaware_resource_mcoa_triggers = 0
qaware_feedback_attempts = 1
collision_repair = NOT_ATTEMPTED
```

所有 `checks` 为 true。

## 10. 计算开销

| 指标 | 结果 |
|---|---:|
| 搜索 wall time | 1215.446 s |
| 单候选完整评价均值 | 44.386 s |
| 单候选完整评价最大值 | 94.400 s |
| 最终 certificate | 39.415 s |
| 搜索 + certificate 观测下界 | 1254.861 s |

当前 profile 的 `total_wall_time_s` 字段由本轮运行脚本在 certificate 前记录，
因此报告采用：

```text
observed_end_to_end_lower_bound_s
= search_wall_time_s
+ refined_best.runtime_s
```

运行脚本已修正为后续实验在证书完成后记录总时间；本轮日志中的原始字段
不做改写。

## 11. 图表与可追溯文件

三联收敛图：

```text
results/v59_gate_c/20261211_u4_n24_g5_qaware_v4/analysis/
  v59_u4_qaware_ga_convergence.png
  v59_u4_qaware_ga_convergence.pdf
  v59_u4_qaware_ga_convergence.svg
  v59_u4_qaware_ga_convergence.tiff
  v59_u4_qaware_ga_convergence.source-data.csv
  v59_u4_qaware_ga_convergence.alignment.json
  v59_u4_qaware_ga_convergence.collision-audit.json
```

横轴分别为：

- GA generation；
- cumulative full evaluations；
- actual search wall-clock time。

最终平面轨迹：

```text
results/v59_gate_c/20261211_u4_n24_g5_qaware_v4/analysis/
  v59_u4_current_trajectories_plain.png
  v59_u4_current_trajectories_plain.pdf
  v59_u4_current_trajectories_plain.svg
  v59_u4_current_trajectories_plain.tiff
  v59_u4_current_trajectories_plain.source-data.csv
```

逐代、逐候选和最终通信汇总：

```text
analysis/qaware_ga_generations.csv
analysis/qaware_failure_summary.csv
analysis/qaware_final_communication_summary.csv
analysis/qaware_ga_summary.json
analysis/qaware_ga_summary.md
full-ga-u4-n24-g5-seed20261204_candidates.csv
full-ga-u4-n24-g5-seed20261204_events.jsonl
full-ga-u4-n24-g5-seed20261204_history.csv
full-ga-u4-n24-g5-seed20261204_profile.json
```

图形 QA：

```text
static preflight: 21 pass, 0 warn, 0 fail
PDF glyph floor: minimum 5.8 pt
rendered collision audit: PASS, 0 fail, 0 warn
```

Gate B/C 封存快照：

```text
results/v59_validation/20261211_gate_b_c_closure_frozen/
  manifest.json
  test_summary.json
  README.md
  source_snapshot/
  result_snapshot/
```

最终源码状态全量回归：

```text
653 passed in 467.47s
```

## 12. 当前可确认与不可确认的结论

可以确认：

- full-fitness GA 主入口已由 Q-aware Resource MCO-A* 接管；
- 24 个初始候选全部得到完整评价尝试，无 Top-4/Top-2 硬筛选；
- 实际可行能耗进入父代、精英和 gBest 更新；
- 局部精炼使用同一 Q-aware 内核；
- 最终解通过 G2A、分离、上传、deadline 和 battery 全部检查；
- 138 次评价没有缓存命中，所有候选都是新染色体；
- 第 0 代后历史最好值没有改善，不能宣称收敛。

不能确认：

- 当前 119 个 `NOT_FOUND` 中有多少在更高 expansion/label 预算下会变为可行；
- 双地图相对 G2A-only 的真实能耗收益；
- 多次 seed 下的稳定性；
- 30、50 或 100 代后的最终表现。

## 13. 建议的下一项技术工作

本轮不修改物理模型、地图、任务和主轨迹目标。下一步应只针对已暴露的
Q-aware 搜索召回率瓶颈：

1. 对 10k expansion guard 做单候选预算敏感性测试，区分真实不可行与预算耗尽；
2. 分析 `(E,Theta,Q)` 标签增长来源，收紧只在确有必要的同节点支配条件；
3. 复用静态 action 容量 profile 与跨候选确定性缓存，但不建立固定候选路径库；
4. 在确认搜索召回率提高后再决定是否扩展到更多 generation 或 seed。

不应把本轮 213598.330 J 与固定组合控制值 211105.069 J 直接混为同一比较，
后者是 Cao-native 固定任务组合控制参考，不是 full-fitness GA 的最终对比成绩。
