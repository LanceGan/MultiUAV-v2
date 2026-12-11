# R6-R10 审核意见响应与 Cao 原生算法复现

日期：2026-12-06  
结论：已实现独立于 Q-aware 回退的 G2A MCO-A* 和 Cao 原生
EEAP-PSO 流程；U=2 已得到完整共同约束可行解，U=4 暴露出论文
离散中断口径与 V5.9 连续评价口径之间的真实差异。

## 1. 对 GPT 审核意见的处理

### 1.1 已同意并落实

- 全种群完整评价只表示外层候选均通过同一联合评价器，不等于内层轨迹或
  通信求全局最优；
- `NOT_FOUND` 不等于数学不可行；
- proxy 仅作辅助，不参与硬淘汰，也不与真实能耗混比；
- GA/PSO 比较必须同时报告代数、候选请求、唯一完整评价、缓存和墙钟时间；
- GA 强制子代唯一与 PSO 允许重复是不同原生机制，不应把 GA 规则强加给 PSO；
- Q-aware `attempt=0` 不能证明全部候选通信可行，必须建立失败漏斗；
- 每轮固定 4 个局部候选覆盖不足；
- 当前 24/10 结果不能解释为收敛；
- 不应先盲目运行 50/100 代。

### 1.2 接受用户纠正

用户指出“应复现 Cao 的 MCO-A* 和 EEAP-PSO，而不是把当前 Q-aware
回退当作其 MCO-A*”。该意见正确。

之前将当前双地图 Q-aware MCO-A* 与 Cao-inspired PSO 组合，只能作为
外层搜索消融，不能称为 Cao 原方法复现。本轮已新增独立 Cao 原生路径
和 PSO 实现，默认 Proposed Method 不变。

## 2. 新增的 Cao 原生 MCO-A*

实现：`v59/cao_mcoa.py`

核心与论文 Section IV-B、Algorithm 1 对应：

- 10 m 规则网格；
- 8 邻域动作空间
  `(±1,0),(0,±1),(±1,±1)`；
- A* 状态为
  `s[n] = (x[n], y[n], discretized cumulative outage[n])`；
- 对于从 `q[n-1]` 到 `q[n]` 的边，计算边平均中断概率；
- 若边平均中断概率 `>= kappa_th`，累计期望连续中断时间增加；
- 若低于 `kappa_th`，连续中断计数清零；
- 任一中间状态超过 `T_max` 则拒绝；
- `g` 为累计水平距离；
- `h` 为目标欧氏距离；
- 栅格状态使用
  `floor(T/Delta_t_disc) * Delta_t_disc` 离散；
- 对所有有向点对预计算 `D(K+1)x(K+1)` 轨迹/距离矩阵。

当前适配从冻结 V5.9 系统配置读取：

```text
kappa_th = 0.5
T_max = 5 s
Delta_U = 10 m
Delta_t_disc = 0.5 s
```

`T_max` 和 `kappa_th` 可由配置覆盖，但没有修改冻结场景参数。

### 2.1 路径缓存

路径独立于当前 Q-aware 回退：

- 每个有向点对只规划一次；
- 缓存键包含起点、终点、目标半径和 exact-target 标志；
- 缓存保存规范化的零时刻动作序列；
- 路线拼接时根据累计路线时间重新平移 action 时间。

U=4、K=24 共预计算：

```text
(K+1) * K = 25 * 24 = 600 条有向轨迹
```

论文边平均规则下：

```text
600 / 600 条 MCO-A* 轨迹成功
```

单进程总预计算时间约 `254.3 s`。因此 MCO-A* 本身并不复杂，主要成本是
一次性全点对轨迹矩阵。

## 3. 新增的 Cao 原生 EEAP-PSO

实现：`v59/cao_native.py`

论文参数：

```text
Np = 50
Niter = 100
Nopt = 20
w_max = 1.2
w_min = 0.3
alpha_p = 0.2
c1 = 0.8
c2 = 2.2
```

### 3.1 从单机多架次映射到多机单架次

论文优化一个包含 K 个 pickup point 的全局访问序列，再用 DP 按载荷和电量
切分为同一 UAV 的多个 trip。

当前问题中：

- 每机固定 6 个任务；
- 所有 UAV 从同一 depot 起飞并返回；
- 不允许跨机任务泄漏。

因此本适配将一个全局序列按连续 6 点切块：

```text
sequence[0:6]   -> UAV 0 route
sequence[6:12]  -> UAV 1 route
sequence[12:18] -> UAV 2 route
sequence[18:24] -> UAV 3 route
```

这相当于将原论文“一架 UAV 跑多次”替换成“U 架 UAV 各跑一次固定六任务
route”，而不是继续使用当前 Q-aware 或 proxy 解码。

### 3.2 PSO 更新

- 第 1 个粒子使用 MCO-A* 距离/能量矩阵上的最近邻序列；
- 其余 `Np-1` 个粒子使用随机排列；
- 每代全部 50 个粒子均根据 MCO-A* 矩阵重新计算；
- pBest/gBest 只使用真实 MCO-A* 路线能量，不使用双地图 proxy；
- 惯性权重严格使用论文指数衰减公式；
- 第二父代按论文 Eq. (62) 选择：

```text
Rev(current), pBest[n], gBest
```

- 使用 OX 交叉；
- 每个 `Nopt` 代或出现新 gBest 时执行 2-opt；
- 2-opt 遍历所有合法连续区间反转，直到 MCO-A* 矩阵目标不再改善；
- 2-opt 从 `pBest[n]` 出发；改进后同时更新 `pBest[n]` 与 gBest。

不再使用：

- 当前双地图 proxy score；
- Q-aware 服务回退；
- Top-2/Top-4 硬淘汰；
- 60-call 截断。

### 3.3 两类评价要区分

1. **Cao 算法内部评价**

   使用预计算的 MCO-A* 有向段能量：

   ```text
   E_route = sum(length_m * e_cruise_J_m)
   ```

   这是论文 D/T 矩阵加推进能耗目标的直接适配。

2. **共同约束证书**

   PSO 结束后，将最终候选交给现有 V5.9 联合评价器，检查：

   - edge-hold；
   - A2G 上传；
   - 机间碰撞；
   - deadline；
   - battery；
   - 当前 G2A 连续风险。

共同评价器只用于证书，不反向篡改 PSO 的 pBest/gBest。

## 4. 运行入口与配置

新增：

```text
configs/v59/cao_native_mcoa_pso.json
experiment/run_v59_cao_native.py
tests/test_v59_cao_mcoa.py
```

运行示例：

```bash
./.venv/bin/python experiment/run_v59_cao_native.py \
  --uav-count 4 \
  --out-dir results/v59_baseline/20261206_cao_native_mcoa_pso/u4
```

输出包括：

- 600 条有向 MCO-A* 矩阵 CSV；
- 每次迭代的 50 粒子评价、2-opt 邻居数和接受数；
- pBest/gBest 对应的最终 routes；
- 最终候选的共同联合评价证书；
- event JSONL；
- profile JSON/Markdown。

冻结口径的 U=4 正式输出目录：

```text
results/v59_baseline/20261206_cao_native_mcoa_pso/u4_paper_average_leg_reset/
```

Proposed Method 与 Cao 原生轨迹对照图：

```text
plots/plot_v59_u4_proposed_vs_cao.py
results/figs_v59_u4_proposed_vs_cao_20261206/
```

图中 Proposed 使用 V5.9 可行解；Cao 使用论文逐 leg G2A 可行解。
两种口径在图中和 provenance 中分别标注。

## 5. U=2 端到端冒烟结果

为验证流程，先运行：

```text
U=2
particles=5
iterations=2
Nopt=2
final full candidates=2
```

结果：

```text
MCO-A* pair status: 156/156 OK
matrix best energy: 149653.30475953728 J
current joint evaluator status: FEASIBLE
joint evaluator energy: 149653.30475953728 J
```

共同评价器完整可行，且与 MCO-A* 矩阵目标一致。这说明：

- 原生 MCO-A* 路径可以生成实际 action；
- 固定六任务多机解码可工作；
- EEAP-PSO 的原生 pBest/gBest 可以降低矩阵目标；
- 最终 route 可以进入现有 edge-hold/A2G 评价链；
- 不是只有 proxy 或 Q-aware 才能得到可行解。

## 6. U=4 正式参数试跑结果

设置：

```text
U=4
K=24
Np=50
Niter=100
Nopt=20
seed=20261204
```

### 6.1 MCO-A* 预计算

```text
600/600 directed trajectories OK
single-process wall time = 254.27–394.25 s observed
```

其中较早一次为254.27 s；冻结口径正式重跑时同时运行全量测试，观测为
394.25 s。MCO 矩阵本身完全确定性，时间差异来自机器负载，不作为性能结论。

### 6.2 PSO 原生目标

```text
initial matrix energy = 216334.056634 J
best matrix energy = 213737.755163 J
improvement = 2596.301471 J = 1.20%
best found at iteration 20
matrix particle evaluations = 5050
2-opt neighbor evaluations = 128616
2-opt accepted improvement rounds = 216
PSO matrix wall time = 0.669 s
```

注意：`0.669 s` 是 MCO-A* 矩阵上的 PSO 时间，不包含 254 s 的轨迹预计算。

### 6.3 U=4 共同约束证书

从最终 pBest 集合按矩阵能量排序，对前 7 个唯一序列执行当前联合评价。
所有 7 个序列：

```text
energy = 213737.755 J
separation = true
upload = true
deadline = true
battery = true
g2a = false
```

按照已冻结的 Cao 原文通信口径，最终状态为：

```text
FEASIBLE_CAO_PAPER_G2A
```

这表示 Cao 论文的逐 leg G2A 约束和所有非 G2A 的共同 V5.9 约束通过，
同时保留 V5.9 route-level 连续风险证书为 `INFEASIBLE`。600 条有向路径在
论文 10 m 边平均口径下全部成功，PSO 也正常优化。差异来自两个约束口径：

- Cao 论文按 10 m 边平均中断概率计算累计连续中断；
- V5.9 当前评价器对整条 polyline 做细粒度连续积分，并在 0.05 s 粒度上
  判断 `theta`。

MCO-A* 状态里每个有向 leg 独立从零中断开始；当前联合评价器则把整条
六任务 route 连续积分。因此某个 leg 在论文矩阵中合格，仍可能在任务边界
继续累计后超过当前 `T_max`。

U=4 代表性的最优点中：

```text
route max theta:
UAV0 = 5.0307 s
UAV1 = 6.0011 s
UAV2 = 4.9886 s
UAV3 = 5.1105 s
```

这说明失败是边界级、可定位的路径约束差异，不是“任务组合数学不可行”，
也不能用当前 Q-aware 结果替代 Cao 的 MCO-A*。

## 7. 已冻结的 Cao 基线路由口径

用户已确认：Cao 基线必须最接近原文，采用：

```text
risk_integration = paper_average
```

具体为：

- 保持 10 m 边平均中断概率；
- 每个有向 leg 独立从零累计连续中断；
- 每个 leg 内部执行论文 Eq. (42)-(49)；
- 每个有向段仅在其自身累计中断不超过 `T_max` 时进入矩阵；
- V5.9 的全 route 0.05 s 连续风险继续报告，但只用于解释跨口径差异，
  不改写 Cao 原方法的状态、边权或可行性。

因此 Cao 原生基线的官方可行性定义为：

```text
Cao paper G2A contract passed
AND
all non-G2A common V5.9 checks passed
```

对应的结果状态为：

```text
FEASIBLE_CAO_PAPER_G2A
```

若所有检查都通过，则状态仍为 `FEASIBLE`。

`risk_integration = "v59_continuous"` 保留为诊断实现，但不进入 Cao 正式
基线，也不作为修改论文算法的理由。

## 8. 对 GPT 审核 P0 的执行情况

| 审核项 | 状态 |
|---|---|
| 独立 G2A-only MCO-A* | 已实现 |
| 多机固定六任务适配 | 已实现 |
| 50/100/Nopt20 EEAP-PSO | 已实现并运行 |
| 全粒子 pBest/gBest | 已实现 |
| 动态惯性 Eq.58 | 已实现 |
| Eq.62 第二父代 | 已实现 |
| OX 交叉 | 已实现 |
| 全邻域 2-opt | 已实现 |
| Q-aware 与 Cao MCO-A* 分离 | 已实现 |
| 共同联合约束证书 | 已实现 |
| U=2 端到端验证 | 已通过 |
| U=4 600 条全点对预计算 | 已通过 |
| U=4 Cao 论文 G2A 可行性 | 已通过 |
| U=4 V5.9 route-level 连续 G2A 诊断 | 未通过，仅作跨口径审计 |
| 失败漏斗 | 待下一阶段 |
| archive 父代/停滞移民 | 待下一阶段 |
| 60/216 个局部邻居完整评价 | 本机间固定六点可先做 60 个 2-opt |

## 9. 建议下一阶段顺序

1. 已冻结 Cao 基线为 `paper_average` 和逐 leg 独立状态；
2. 做逐 leg 的连续风险与论文平均风险差异审计；
3. 对 U=4 有竞争力的 route 做任务边界中断余量分析；
4. 若采用共同连续口径，再运行 U=4 的 `v59_continuous` 全点对预计算；
5. 对最终 pBest 候选记录完整失败漏斗；
6. 再运行 GA/PSO 的 60 个 2-opt 和 216 个跨机 swap 局部邻域；
7. 最后进行 10/30 代、多 seed 和正式参数冻结。

## 10. 未修改和保留项

- 未修改 System Model；
- 未修改冻结地图、任务数据或每机六任务约束；
- 未修改 edge-hold 协议；
- 未修改总推进能耗目标；
- 旧 60-call、Cao-inspired proxy 基线、全种群 24/10 结果均保留；
- Proposed Method 默认路径仍走当前 service-aware/Q-aware 评价链。

## 11. 验证状态

- 全量测试：`633 passed`（该轮收集早于最后一个 MCO cache/time 单测）；
- Cao 原生专项测试：`3 passed`；
- 当前测试集合总数：`634`；
- U=2 原生 Cao 端到端联合评价：`FEASIBLE`；
- U=4 原生 Cao 在论文边平均口径下：MCO-A* 预计算成功、PSO 正常，
  官方状态为 `FEASIBLE_CAO_PAPER_G2A`；
- 同一最终序列在 V5.9 route-level 连续 G2A 诊断下仍为 `INFEASIBLE`，
  该结果与 Cao 官方可行性分开保存，不改写原文口径。
