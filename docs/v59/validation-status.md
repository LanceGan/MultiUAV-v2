# V5.9 Validation Status

Date: 2026-12-04 Asia/Shanghai

The frozen 10 MHz maps are authoritative. The 20 MHz value in the imported
system config is retained verbatim as source material but is not used for A2G
rate calculation.

## Gate 1: Map and task query

**PASS**

- 25 query points: one depot and the 24-task pool.
- All G2A probabilities are in `[0,1]`.
- Every point returns 21 finite A2G linear-SNR sectors.
- Every best-sector rate is positive.
- Depot `(2000,1700)` has G2A coverage `1.0` and best A2G rate
  `10.344 MB/s`.
- Weak G2A points are tasks `7,15,21,24`.
- These weak points cannot support full on-point upload without crossing the
  configured G2A dwell limit; this is not a task infeasibility result because
  buffered upload can occur elsewhere.

Report:
`results/v59_validation/20261204_map_task_query/v59_task_depot_radio_query.md`

## Gate 2: Single-UAV closed-route micro validation

**PASS**

Normal case, task 4:

- 688.235 m closed route, 34.412 s, 6135.628 J.
- 190/190 MB uploaded, buffer empty before return.
- Maximum G2A Theta `0 s`.

Stress case, task 7:

- 2705.758 m closed route, 135.288 s, 24121.865 J.
- 297/297 MB uploaded, buffer empty before return.
- Maximum G2A Theta `4.444766 s`, below the `5 s` limit.

Reports:

- `results/v59_validation/20261204_single_uav_micro/v59_single_uav_task4_closed_route.md`
- `results/v59_validation/20261204_single_uav_micro_stress/v59_single_uav_task7_closed_route.md`

## Gate 3: Static A2G exclusive assignment

**PASS**

- UAVs at tasks 5 and 21 both prefer sector 18.
- The exclusive allocator assigns sector 18 to the first UAV and sector 19 to
  the second.
- No sector is reused.
- An empty buffer releases its A2G sector.

Report:
`results/v59_validation/20261204_a2g_exclusive/v59_a2g_exclusive_static.json`

## Gate 4: U=2 integration bootstrap

**PASS**

This is the first complete `U=2, K=12` full-constraint integration witness.
It uses a fixed balanced task order, risk-aware A* trajectories and a greedy
exclusive-sector upload scheduler. It is not yet the final GA/Split-DP or
Algorithm 4 optimization result.

- Routes: `4,2,1,3,5,6` and `9,7,8,10,12,11`.
- Makespan: `566.588 s`.
- Fleet propulsion energy: `200245.254 J`.
- Maximum G2A Theta: `1.910511 s` and `1.526664 s`.
- Minimum post-exemption separation: `27.596 m`.
- Peak buffers: `287 MB` and `297 MB`.
- Upload feasibility holds consistently at `1/0.5/0.25/0.125/0.05 s`
  algorithm intervals using exact per-cell lower-bound A2G rates.
- The `0.05 s` witness uses 13 interval-boundary sector switches per UAV.

Scope limitation: the upload witness currently assumes that the A2G association
may change at each finite interval boundary. This is a numerical
implementation protocol, not yet a frozen real switching policy. The state
equation, G2A risk and collision checks are continuous; the upload schedule is
a finite-interval lower-bound certificate.

Report:
`results/v59_validation/20261204_gate4_u2/v59_gate4_u2_integration.md`

## Next stage

An initial Algorithm 1 implementation is now connected:

- deterministic permutation population and OX/mutation,
- geometric proxy route costs,
- Top-B Split DP,
- diverse expensive-inner selection,
- full-map fixed-partition evaluation.

A bounded one-generation U=2 profile with exact `6/6` task counts and four
local candidates evaluated eight full inner partitions. It found a feasible
route partition:

```text
(10,12,11,6,5,3) / (4,2,1,8,7,9)
```

Refined `0.05 s` results:

- Energy: `173918.898 J`, improved from Gate 4 `200245.254 J`.
- Makespan: `488.630 s`.
- Maximum G2A Theta: `3.498897 s` / `1.472147 s`.
- Minimum separation: `14.641 m`.
- Peak buffers: `243 MB` / `297 MB`.
- Final buffers: `0 MB` / `0 MB`.
- All full checks pass.

The earlier `1/11` and `2/10` partitions remain diagnostic only. They are now
excluded from Split DP, warm-start validation and local-search proposal
generation in the main experiment.

## Conflict-window repair

A bounded geometric detour repair is now integrated. On the balanced candidate
`(4,2,7,9,10,12)/(11,6,5,3,1,8)`, the independent trajectories had minimum
separation `7.654 m`. A 20 m detour inserted near the earliest conflict raised
the minimum to `25.156 m`; G2A, upload, deadline and battery all remained
feasible. The repaired energy is `219008.958 J`.

The repaired candidate enters the feasible archive but does not beat the current
`173918.898 J` best solution.

Report:
`results/v59_validation/20261204_optimizer_profile/v59_u2_ga_profile.md`

Independent finest-interval revalidation:

- `results/v59_validation/20261204_optimizer_profile/v59_u2_balanced_best_validation.json`
- BvN: 1144 intervals, 449 slices, maximum residual `0.0`.

## Current bounded optimizer profile

Formal protocol:
`configs/v59/formal_protocol.json`

The formal single-seed protocol fixes seed `20261204`, exact `6` tasks per UAV,
`30` generations / `60` unique inner calls, dual-map GA proxy, local candidates
`4`, feasible archive `3`, diagnostic upload interval `0.25 s`, final upload
interval `0.05 s`, and service LP interval `0.5 s`.

The dual-map route proxy uses cached directed task edges and samples each edge
at 500 m resolution. It combines direct-route propulsion energy, sampled G2A
expected outage, A2G maximum-rate upload capacity, payload capacity deficit,
deadline violation and task-buffer violations. It is an ordering surrogate, not
a feasibility or optimality certificate.

The diversified U=2 run consumed the full 60-call inner budget and terminated
at generation 16. Local search was triggered at generation 0, every five
generations, or after a new feasible best. Population diversity injection kept
producing unseen proxy partitions after proxy stagnation.

Current best:

```text
(10,12,11,6,5,3) / (4,2,1,8,7,9)
```

- Exact task counts: `6/6`.
- Energy: `173918.898 J`.
- Makespan: `488.630 s`.
- G2A maximum Theta: `3.498897 s` / `1.472147 s`.
- Minimum separation: `14.641 m`.
- Peak buffers: `243 MB` / `297 MB`.
- Final buffers: `0 MB` / `0 MB`.
- Cumulative service LP: `FEASIBLE`, zero deficit.
- `0.05 s` fixed-sector lower-bound upload witness passes.

The outer optimizer uses a three-elite feasible archive and does not charge
cached duplicate partitions against the inner-call budget. When proxy fitness
stagnates, proxy elites, archive-elite permutations and deterministic random
immigrants are injected to avoid repeated cached partitions.

Phase-I local repair is also active for failed ordinary candidates. The latest
run used 22 Phase-I inner calls and recovered several collision-failed
partitions through local route-order changes; the best energy did not improve
beyond the current incumbent.

An initial Algorithm 3 cumulative service LP is now implemented and connected
to the fixed-partition inner evaluator:

- sparse `b[u,m,n]` upload variables and cumulative `S[u,n]` service,
- per-UAV and per-sector interval-time capacity,
- arrival causality and buffer upper bounds,
- final-return clearance,
- Phase-I buffer/final slack objective for infeasibility diagnostics.

For the current U=2 best partition, HiGHS returns optimal `FEASIBLE` with zero
deficit at a `0.5 s` LP interval. The `0.05 s` fixed-sector lower-bound upload
witness additionally passes as the executable conservative certificate.

Birkhoff-von Neumann recovery is also implemented for LP service matrices. For
the current balanced U=2 partition:

- LP intervals: `991`,
- recovered association slices: `470`,
- maximum decomposition residual: `0.0`.

This proves the fractional interval capacities are decomposable into exclusive
association slices under the stated interval-switching model. The real V5.9
switching policy remains unresolved, so the fixed-interval lower-bound upload
witness remains the conservative executable certificate.

## U=3 first complete feasible solution

The formal U=3 profile used exact `6/6/6` task counts, the dual-map proxy and
the full `60`-call budget. It produced a full-feasible integration witness:

```text
UAV 0: 14,15,6,11,18,17
UAV 1: 9,7,8,16,10,12
UAV 2: 4,2,13,1,3,5
```

- Energy: `235527.712 J`.
- Makespan: `537.864 s`.
- G2A maximum Theta: `3.498897`, `1.472147`, `1.910511 s`.
- Pairwise minimum separations: `110.897`, `109.552`, `27.596 m`.
- Peak buffers: `243`, `297`, `287 MB`.
- Final buffers: `0 MB` for all UAVs.
- Service LP: `FEASIBLE`, zero deficit.
- BvN: 1096 intervals, 708 slices, zero residual.
- Final `0.05 s` fixed-interval upload witness passes.
- Formal run: 13 generations, 60/60 inner calls, 21 Phase-I repairs.

Report:
`results/v59_validation/20261204_optimizer_profile/v59_u3_balanced_best_validation.md`

## U=4 first complete feasible solution

The formal U=4 profile used exact `6/6/6/6` task counts, the dual-map proxy and
the full `60`-call budget. It produced a full-feasible integration witness:

```text
UAV 0: 4,2,13,1,19,20
UAV 1: 3,5,21,6,15,14
UAV 2: 17,18,11,24,12,10
UAV 3: 23,16,8,22,7,9
```

- Energy: `281892.303 J`.
- Makespan: `439.605 s`.
- G2A maximum Theta: `3.416535`, `1.132898`, `1.811163`, `2.157555 s`.
- Six pairwise minimum separations range from `17.678 m` to `85.627 m`.
- Peak buffers: `287`, `241`, `243`, `297 MB`.
- Final buffers: `0 MB` for all UAVs.
- Service LP: `FEASIBLE`, zero deficit.
- BvN: 907 intervals, 993 slices, zero residual.
- Final `0.05 s` fixed-interval upload witness passes.
- Formal run: 11 generations, 60/60 inner calls, 32 Phase-I repairs.

Report:
`results/v59_validation/20261204_optimizer_profile/v59_u4_balanced_best_validation.md`

U=2, U=3 and U=4 now all have formal-protocol witnesses using the same
dual-map proxy, seed, exact task balancing and 60-call budget.
