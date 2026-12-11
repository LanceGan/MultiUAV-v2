# Gate A：G2A 资源约束 MCO-A* 实现与控制实验

日期：2026-12-09  
范围：仅 G2A 轨迹内核；未扩展 GA、未增加基线、未修改物理模型

## 1. 结论

本轮完成了独立的连续 G2A 资源约束 MCO-A*：

- 搜索状态为非支配标签 `(q, Theta_in)`；
- 每个节点保留必要的 `(g, Theta_out)` Pareto 标签；
- `g` 为实际推进能耗 `e_c L`；
- `h` 为到目标圆盘或精确 depot 的能量距离下界；
- G2A 只作为硬约束，风险不进入目标函数；
- 运动边内部使用现有地图插值规则检查峰值；
- `Theta` 在任务点之间连续传递，不重置；
- 首次入盘后，下一条 leg 从实际入盘位置继续。

U=4 固定任务 2×2 控制实验中，四组最终解均通过当前 V5.9 统一检查。

## 2. 当前旧风险 A* 的真实结构

源码：`v59/path_planner.py`

### 2.1 搜索状态

旧风险 A* 的状态为：

```text
s = (grid_node, time_bucket)
```

其中 `time_bucket` 只在存在其他 UAV 预留轨迹时用于检查时间桶内的碰撞。
它不包含累计中断时间 `Theta`，也不包含缓存 `Q`。

### 2.2 每米风险惩罚

对 grid node a 到 b 的一条运动边：

```text
length = ||q_b - q_a||
duration = length / V
p_bar = (p_out(q_a) + p_out(q_b)) / 2
outage_s = p_bar * duration
weak_penalty = max(0, max(p_out(q_a), p_out(q_b)) - 0.5) * duration
```

实际 `g` 更新为：

```text
g' = g
    + length
    + risk_weight * outage_s
    + peak_weight * weak_penalty
```

默认：

```text
risk_weight = 1000 m/outage-s
peak_weight = 100
```

### 2.3 启发式

```text
h(q) = 到目标圆盘或精确目标的距离
f = g + h
```

### 2.4 局限

- `Theta` 不是搜索状态；
- 风险惩罚是软代价，不是硬约束；
- 生成完整路线后才做连续 `Theta` 检查；
- 搜索可能为了降低风险惩罚而选择远长于必要、但仍满足 5 s 的路线。

## 3. 新连续资源 MCO-A*

源码：`v59/resource_mcoa.py`

### 3.1 搜索状态

每个搜索标签为：

```text
l = (q, Theta_in, Theta_out, Theta_peak, E, L, parent, action)
```

搜索键为：

```text
(grid_node, Theta_out)
```

每个节点维护 Pareto 标签集合，不把不同 `Theta` 的位置状态错误合并。

标签 A 支配 B 的条件：

```text
A.E <= B.E
and
A.Theta_out <= B.Theta_out
```

若一个节点超过配置的标签上限，搜索返回 `NOT_FOUND`，不静默声称完整。

### 3.2 g 函数

```text
g(q) = e_c * L(q)
```

其中：

```text
e_c = 8.915013334359898 J/m
L(q) = 累计水平飞行距离
```

### 3.3 h 函数

普通任务：

```text
h(q) = e_c * max(0, ||q - target|| - r_target)
```

精确 depot：

```text
h(q) = e_c * ||q - depot||
```

总评价：

```text
f = g + h
```

### 3.4 Theta 转移和边内峰值

对一条运动边 `q_a -> q_b`，调用与最终检查一致的连续风险积分：

```text
R(q_a, q_b, Theta_in)
    -> (Theta_out, Theta_peak)
```

若：

```text
Theta_peak > T_max
```

该边直接拒绝。

风险函数使用：

- 实际地图网格边界；
- 地图插值后的二次单元内近似；
- `p_out < 0.5` 的稳定段清零；
- 弱覆盖段按期望中断时间累计；
- 0.05 s 不被当作唯一连续证书，而是执行阶段积分步长。

### 3.5 跨航段传递

路线拼接时：

```text
leg 0: Theta_in  = 0
leg n: Theta_in  = leg(n-1).Theta_out
```

任务点不自动清零。

### 3.6 首次入盘

- 任务 leg 以第一次进入 10 m 任务圆盘为终点；
- 下一 leg 从该实际入盘点继续；
- depot 使用精确闭合并返回。

## 4. 源码修改

新增：

```text
v59/resource_mcoa.py
tests/test_v59_resource_mcoa.py
experiment/run_v59_g2a_planner_control.py
experiment/analyze_v59_g2a_planner_control.py
```

修改：

```text
v59/inner_evaluator.py
v59/parallel_eval.py
```

`inner_evaluator.py` 新增轨迹规划模式：

```text
service_aware  当前主评价器默认模式
risk_astar     旧风险 A* 控制模式
resource_mcoa  连续资源 MCO-A* 控制模式
cao_mcoa       Cao 原生路径模式
```

默认主方法行为保持不变。

## 5. 单元测试

测试文件：

```text
tests/test_v59_resource_mcoa.py
```

覆盖：

1. 零风险地图中，最短距离路线的代价等于 `e_c L`；
2. 边内中断峰值超过 `T_max` 时拒绝；
3. 下一航段 `Theta_in` 等于上一航段 `Theta_out`；
4. 高风险短走廊不可行时，选择更长但满足 Theta 的绕行。
5. 同一节点上“低能耗/高Theta”和“高能耗/低Theta”标签互不支配；
6. 运动边先超限后恢复到稳定区时，最终 Theta 为0但峰值超限，仍必须拒绝。
7. 3×3 小图上的连续 G2A 结果与穷举所有简单路径得到的最短可行路线一致。

测试结果：

```text
7 passed
```

同时与 inner evaluator 测试联合运行：

```text
7 passed
```

全量回归：

```text
642 passed
642 tests collected
```

该次回归包含 Gate A 新增的全部 8 项专项测试。

## 6. U=4 固定任务 2×2 控制实验

固定任务组合：

- Proposed 当前 U=4 最好任务顺序；
- Cao-native U=4 最好任务顺序。

固定轨迹规划器：

- 旧 Risk A*；
- 新 Resource MCO-A*。

### 6.1 最终可行能耗

所有结果都经过相同的 V5.9 联合检查，包括 edge-hold、上传、碰撞修复、
deadline 和 battery。

| 任务组合 | 旧 Risk A* | Resource MCO-A* | 规划器改善 |
|---|---:|---:|---:|
| Proposed | 281290.965 J | **213967.179 J** | -67323.786 J (-23.93%) |
| Cao-native | 295851.060 J | **211105.069 J** | -84745.991 J (-28.64%) |

### 6.2 任务组合效应

| Planner | Proposed 组合 | Cao 组合 | Cao - Proposed |
|---|---:|---:|---:|
| Risk A* | 281290.965 J | 295851.060 J | +14560.095 J (+5.18%) |
| Resource MCO-A* | 213967.179 J | 211105.069 J | -2862.110 J (-1.34%) |

### 6.3 解释

- 在同一 Resource MCO-A* 下，Cao 任务组合比 Proposed 组合低
  `2862.110 J`，即 `1.34%`；
- 在同一任务组合下，将旧 Risk A* 换成 Resource MCO-A*，
  可降低 `23.93%–28.64%`；
- 因此此前观察到的大能耗差距不能只归因于任务分配；
- 旧风险 A* 的软风险惩罚会明显拉长路线，是控制实验中更大的直接来源；
- 任务组合仍有影响，但当前 U=4 样本中其效应约为 1.34%。

### 6.4 说明 Cao 的 213.738 kJ

Cao 原生 MCO-A* 的 `213737.755 J` 是：

- 论文逐 leg、10 m 边平均口径；
- 未通过 V5.9 route-level 连续检查；
- 因此不能直接与本表比较。

在本次控制实验中，Cao 的任务顺序重新经过连续 Resource MCO-A* 和统一
V5.9 检查后，得到 `211105.069 J` 的完整可行解。

### 6.5 碰撞修复

原始轨迹与碰撞修复后最终能耗：

| 任务组合 | Planner | 修复前 | 修复后 | 增量 |
|---|---|---:|---:|---:|
| Proposed | Risk A* | 280934.364 J | 281290.965 J | +356.600 J |
| Proposed | Resource MCO-A* | 213610.578 J | 213967.179 J | +356.600 J |
| Cao | Risk A* | 295494.460 J | 295851.060 J | +356.600 J |
| Cao | Resource MCO-A* | 211105.069 J | 211105.069 J | 0 J |

除 Cao 组合的 Resource MCO-A* 外，其余三组需要局部碰撞绕行；最终均可行。

## 7. 逐航段数据

逐航段记录包含：

- task_id；
- 距离；
- `Theta_in`；
- `Theta_out`；
- `Theta_peak`；
- expansions；
- labels created/pruned。

文件：

```text
results/v59_validation/20261209_g2a_planner_control_u4_full_risk_budget/
  v59_u4_g2a_planner_control_legs.csv
```

完整实验结果：

```text
v59_u4_g2a_planner_control.json
v59_u4_g2a_planner_control.csv
v59_u4_g2a_planner_control_analysis.md
```

## 8. 当前限制

1. Resource MCO-A* 当前是静态单航段资源搜索；多 UAV 同时性主要依赖
   统一最终检查与后置碰撞修复，尚未把其他 UAV 的时间占用直接放入
   G2A 标签扩展。
2. Pareto 标签数量当前没有做近似桶压缩；超过节点上限返回 `NOT_FOUND`。
3. 旧 Risk A* 在 5000 次 expansion 下会对 U=4 路线返回 `NOT_FOUND`；
   控制实验将其扩大到 200000 次后才完成。该差异已保留。
4. 尚未加入 A2G 缓存状态 `Q`；这是下一阶段 Gate B。
5. 当前控制实验固定单 seed、单任务组合，只用于归因，不是统计性能结论。

## 9. 证据文件

```text
v59/path_planner.py
v59/resource_mcoa.py
v59/inner_evaluator.py
tests/test_v59_resource_mcoa.py
experiment/run_v59_g2a_planner_control.py
experiment/analyze_v59_g2a_planner_control.py
```

源码基线：`d3daa45f6a014a75477bdb0c5af01f50829c974e`，
当前修改仍在工作区，尚未提交。
