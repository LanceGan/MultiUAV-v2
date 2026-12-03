# MultiUAV Pre-V4.3 Results Archive

Archive date: 2026-12-03

This archive preserves the experiment assets produced before the V4.3 system
model and optimization problem superseded them. Original files were not moved
or deleted.

## Source snapshots

| Snapshot | Reference |
|---|---|
| Mac working tree | `dfb30fc5abc1488b916d33fcf93db2b2febe2570` |
| Remote `feat/mac` | `dfb30fc5abc1488b916d33fcf93db2b2febe2570` |
| Remote `feat/win` | `dc365a2571a7abbe62d975e6e27076ad008b9954` |
| `feat/win` data commit included | `1abe6c9` |
| Shared merge base | `a07cc9123d0e901edf79d0ee033dc1afdf215c3a` |

The Mac and Windows branches had diverged before this archive. Both result
snapshots are preserved because `origin/feat/win` contains U=4 and MA-D3QN
artifacts that are absent from the Mac working tree.

## Contents

```text
mac-working-tree-results-20261203.tar.zst
    Complete local results/ directory, including runs, figures, frozen
    snapshots, generated plots, logs, and local caches.

win-feat-win-results-1abe6c9.tar.zst
    Tracked results/ tree from origin/feat/win at the archived commit.

paper-handoff-20261203.tar.zst
    All paper_handoff/ packages available at archive time.

MultiUAV_System_Model_V4_3.md
    The replacement system model that superseded the archived experiments.
```

## Restore examples

Restore into an empty temporary directory, not directly over a live working
tree:

```bash
mkdir -p /tmp/multiuav-archive-restore
tar --zstd -xf mac-working-tree-results-20261203.tar.zst \
  -C /tmp/multiuav-archive-restore
tar --zstd -xf win-feat-win-results-1abe6c9.tar.zst \
  -C /tmp/multiuav-archive-restore
```

## Use boundary

These results belong to historical model versions with different objectives,
resource assumptions, map parameters, communication constraints, and
trajectory semantics. They must not be presented as V4.3 results.

The archive is kept for:

- engineering provenance;
- regression and parser checks;
- recovery of previously produced figures or checkpoints;
- honest reporting of historical negative results.

New V4.3 experiments must be run with the new scenario, map, objective,
continuous-outage model, cache semantics, A2G scheduler, and unified evaluator.
