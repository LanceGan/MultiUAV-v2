# V5.9 Paper-Level Algorithm Positioning

Date: 2026-12-05 Asia/Shanghai

## Decision

The paper-level algorithm will follow the structure of the Cao base paper:

```text
global task-sequence search
-> decoding and full evaluation
-> local refinement
-> next iteration
```

The implementation concepts previously named Phase-I and Phase-II will not be
presented as separate paper-level algorithmic contributions.

Instead:

- feasibility repair is part of the **Evaluation and Feasibility Repair Layer**;
- energy refinement is part of **local search/refinement**;
- infeasible candidates may be repaired within a bounded budget;
- if no complete feasible witness is found, the candidate is assigned infinite
  cost and excluded from the feasible archive;
- no completeness or mathematical global-optimality claim is made for the
  bounded trajectory/communication search.

## Paper-Level Proposed Method

```text
Dual-map Q-aware MCO-A*
-> fixed equal-six-task GA
-> Evaluation and Feasibility Repair
    - G2A trajectory construction
    - A2G fixed-sector service propagation
    - cache Q propagation
    - edge-hold exclusive scheduling
    - bounded repair if infeasible
-> full fleet energy evaluation
-> 2-opt / equal swap / paired relocate / 2-opt*
-> next GA generation
-> best verified feasible solution
```

## Correspondence with Cao's Paper

| Cao paper | This paper |
|---|---|
| MCO-A* | Dual-map Q-aware MCO-A* |
| PSO global search | GA global permutation search |
| DP decoding and evaluation | Fixed equal-block decoding plus complete edge-hold evaluation |
| Infeasible batch cost = infinity | Infeasible/not-found candidate excluded from feasible archive |
| 2-opt local refinement | 2-opt and equal-count local operators |
| Iterative convergence | GA iterations with best-feasible archive |

## Claim Boundary

The following are allowed:

- best complete feasible solution found under a fixed seed and shared budget;
- empirical iteration/convergence behavior;
- comparison under identical tasks, maps, constraints and evaluation rules;
- deterministic scale probe.

The following are not allowed unless separately proven:

- complete implementation of all internal Algorithm 1-4 engineering phases;
- mathematical global optimum;
- proof of local optimum;
- complete communication-search coverage;
- exact feasibility certificate independent of the frozen evaluation protocol.

