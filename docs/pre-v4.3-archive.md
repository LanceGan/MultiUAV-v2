# Pre-V4.3 Results Archive

The pre-V4.3 experiment results were archived locally on 2026-12-03 before the
V4.3 system model became authoritative.

Archive directory:

```text
archive/pre_v4_3_20261203/
```

The large `.tar.zst` payloads are intentionally ignored by Git. Their checksums,
restore instructions and source commit identities are stored in:

```text
archive/pre_v4_3_20261203/README.md
archive/pre_v4_3_20261203/SHA256SUMS
```

The archive contains both sides of the then-diverged branches:

- Mac working-tree results at `dfb30fc`;
- `origin/feat/win` tracked results at `1abe6c9`;
- all available `paper_handoff/` packages;
- the authoritative V4.3 system-model specification.

These files are historical evidence only. They must not be mixed with new V4.3
experiments.
