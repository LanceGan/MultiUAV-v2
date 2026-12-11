# V5.9-R5 Edge-Hold Formal Results Status

Date: 2026-12-05 Asia/Shanghai

## Protocol

- Protocol: `V5.9-R5-edge-hold-single-seed-1`
- Seed: `20261204`
- No warm start at any scale
- Fixed equal six-task blocks
- Real-map corridor Q-aware A* fallback enabled
- Cross-UAV conditional sector reservations enabled
- Final communication witness: asynchronous action-aligned edge-hold
- Legacy service LP/BvN not used as executable feasibility

## U=2

Status: complete.

```text
routes:
  UAV0: 10,12,11,6,5,3
  UAV1: 4,2,1,8,7,9

energy:             173188.311 J
makespan:           486.412 s
minimum separation:  27.596 m
inner calls:         60/60
GA generations:      16
edge-hold witness:   PASS
service fallback:    0
```

Comparison with legacy interval-rematching profile:

- energy: `-730.587 J` (`-0.420%`);
- makespan: `-2.217 s`;
- minimum separation: `27.596 m` versus legacy `12.244 m`.

## U=3

Status: complete.

```text
routes:
  UAV0: 14,15,6,11,18,17
  UAV1: 9,7,16,8,10,12
  UAV2: 4,2,13,1,3,5

energy:             235507.068 J
makespan:           537.616 s
minimum separation:  27.596 m
inner calls:         60/60
GA generations:      13
edge-hold witness:   PASS
service fallback:    0
```

Comparison with legacy interval-rematching profile:

- energy: `-20.644 J` (`-0.0088%`);
- makespan: `-0.248 s`;
- minimum separation: `27.596 m` in both profiles for the selected fleet.

## U=4

Status: complete.

```text
routes:
  UAV0: 4,2,13,1,19,20
  UAV1: 3,5,21,6,15,14
  UAV2: 17,18,11,24,12,10
  UAV3: 23,16,8,22,7,9

energy:             281362.408 J
makespan:            438.652 s
minimum separation:   10.607 m
inner calls:          60/60
GA generations:       11
edge-hold witness:    PASS
collision repair:     FEASIBLE
```

The minimum separation is above 10 m after a repaired collision window.

Comparison with legacy interval-rematching profile:

- energy: `-529.896 J` (`-0.188%`);
- makespan: `-0.953 s`.

## Legacy result classification

The results in:

```text
results/v59_validation/20261204_optimizer_profile/
```

remain archived as:

```text
legacy_subinterval_matching_probe
```

They are not final evidence under the edge-hold execution model.
