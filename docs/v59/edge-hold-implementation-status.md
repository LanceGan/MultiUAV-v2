# V5.9-R5 Edge-Hold Implementation Status

Date: 2026-12-05 Asia/Shanghai

Paper-level positioning is frozen in:
`docs/v59/paper-algorithm-positioning.md`.

## Completed in the current implementation

- Removed historical warm start from the optimizer for every scale.
- Added fixed equal-block task decoding (`v59/equal_block.py`):
  - GA permutation is cut every six tasks;
  - variable-length Split DP is bypassed in the equal-count mode;
  - legal local operations preserve equal task counts.
- Added explicit A* movement actions:
  - orthogonal action duration `0.5 s`;
  - diagonal action duration `sqrt(2)/2 s`;
  - non-grid starts use an explicit connector action;
  - task first-entry truncates the containing action at the exact circle boundary;
  - simplified `points_m` remain available for plotting while `actions` remain the
    authoritative communication slots.
- Added asynchronous action-aligned edge-hold scheduling (`v59/edge_hold.py`):
  - one fixed sector during a positive-buffer action;
  - association may continue across actions;
  - no sector change inside an action;
  - empty cache releases immediately;
  - another UAV may reuse the sector only from its own later action boundary;
  - fixed-sector integration uses numerical substeps no larger than `0.05 s`.
- Added a limited exact edge-hold MILP fallback (`v59/edge_hold_milp.py`) for
  small conflict instances, including the Top-U counterexample.
- Added deterministic multi-start sector ordering around the edge-hold greedy;
  the first unperturbed trial remains the default and additional trials are
  attempted only after failure.
- Connected the inner evaluator to the edge-hold scheduler.
- Added an independent best-fixed-sector planning diagnostic that propagates
  `Q` across A* actions and rejects a route before exclusive scheduling if even
  the per-action independent capacity cannot satisfy its buffer targets.
- Removed the legacy interval-rematching LP/BvN result from the executable
  feasibility checks. The old model is retained only as historical diagnostic
  code and is reported as `NOT_RUN` by the current inner evaluator.
- Added synthetic service-aware resource-label A* (`v59/service_aware.py`):
  - state includes exact cache `Q`;
  - fixed-sector capacity is selected per action;
  - G2A `Theta` peak/end constraints can reject a service-rich path;
  - same-node labels are not collapsed solely by position.
- Added a real-map corridor resource A* (`v59/map_service_planner.py`):
  - searches around the G2A base leg on the real 10 m grid;
  - maintains exact cache `Q`, time, energy and G2A `Theta`;
  - uses fixed-sector service capacity per movement action;
  - replaces the base leg only when its independent service is insufficient;
  - can reject sectors whose reserved positive-buffer intervals overlap the
    proposed action occupation;
  - is connected to the sequential closed-route planner used by the inner evaluator.
- Sequential UAV planning carries reservations from earlier planned routes into
  later service-aware fallback searches; the final fleet-wide edge-hold schedule
  remains authoritative.
- Closed-route planning now retries with progressively stronger earlier-leg
  preupload targets: `D0`, half of available cache, then all available cache.
  This is a bounded Phase-I feedback mechanism for future service deficits.

## Tests

Current related suite:

```text
88 passed
```

Covered:

- equal-block decoding and legal equal-count neighborhoods;
- action durations and non-grid connector actions;
- exact task-entry action truncation;
- edge-hold fixed-sector integration;
- asynchronous overlapping actions and exclusive sectors;
- early queue clearance and later sector reuse;
- no mid-action connection or sector switch;
- edge-hold integration inside the full V5.9 inner evaluator;
- Q-aware path examples corresponding to A2G-T01–T07/T10 semantics.

## Smoke profile

An un-warm-started U=2 smoke profile was run:

```text
generations: 1
inner calls: 2 / 2
status: FEASIBLE
energy: 194612.503 J
makespan: 605.075 s
communication model: asynchronous action-aligned edge-hold
```

Result:

```text
results/v59_validation/20261205_edge_hold_smoke/
```

One-candidate smoke checks also produced feasible edge-hold witnesses:

- U=3: `245767.843 J`;
- U=4: `281362.408 J`, including a repaired collision window.

These are connectivity/performance probes only.

The smoke result is an implementation check, not a formal scale result.

Full U=2 60-call edge-hold profile:

```text
results/v59_validation/20261205_edge_hold_formal_u2/
```

Completed result:

- 60/60 unique inner calls;
- 16 generations;
- energy `173188.311 J`;
- makespan `486.412 s`;
- minimum separation `27.596 m`;
- edge-hold upload witness PASS;
- all `g2a/separation/upload/deadline/battery` checks pass;
- no service fallback was needed for the selected routes;
- source SHA-256:
  `1a5fa956c04d8be710c83e70ee6dea816f7c1d538f501065f9cad028bf67ebde`.

Full U=3 60-call edge-hold profile:

```text
results/v59_validation/20261205_edge_hold_formal_u3/
```

Completed result:

- 60/60 unique inner calls;
- 13 generations;
- energy `235507.068 J`;
- makespan `537.616 s`;
- minimum separation `27.596 m`;
- edge-hold upload witness PASS;
- all `g2a/separation/upload/deadline/battery` checks pass;
- no service fallback was needed for the selected routes;
- source SHA-256:
  `3c2dc8a0912329892f49865e904c74955dd554a103d6da6fea60c11bd52b7014`.

Full U=4 60-call edge-hold profile:

```text
results/v59_validation/20261205_edge_hold_formal_u4/
```

Completed result:

- 60/60 unique inner calls;
- 11 generations;
- energy `281362.408 J`;
- makespan `438.652 s`;
- minimum separation `10.607 m` after repaired collision window;
- edge-hold upload witness PASS;
- all `g2a/separation/upload/deadline/battery` checks pass;
- source SHA-256:
  `26d62420442ec00fb822fed9c607042427cf7a76a0759a319ae7b2068e979134`.

## Not yet completed

- Extend the limited exact MILP fallback to larger failed greedy instances within
  a practical solver budget.
- Extend collision repair beyond one worst conflict window and one adjusted UAV.
- Complete integrated EH07/EH08/EH10 end-to-end acceptance coverage; the
  underlying semantics and small exact MILP cases are covered separately.
- Generalize communication-deficit feedback beyond the bounded route-level
  preupload retries.
- Optionally add internal feasibility-repair and local energy-refinement layers;
  they are not paper-level algorithm modules under the frozen positioning.

## Legacy result classification

All results under:

```text
results/v59_validation/20261204_optimizer_profile/
```

were produced by the earlier interval-rematching prototype and should be
classified as:

```text
legacy_subinterval_matching_probe
```

They are not final evidence under the current edge-hold execution model.

