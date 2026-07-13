# ImageGen Engineering Plans

Generated on 2026-07-09 against commit `4e3b5c6`. Executors work in isolated
worktrees; the reviewer owns this index and integration.

## Execution order and status

| Plan | Title | Priority | Effort | Depends on | Status |
|---|---|---:|---:|---|---|
| 001 | Make training accumulation and resume exact | P1 | L | - | DONE (reviewed at `084af91`) |
| 002 | Pin and harden external artifacts | P1 | M | - | DONE (reviewed at `4d3c458`) |
| 003 | Establish complete CI, validation, and operational docs | P1 | M | - | DONE (reviewed at `5b24016`) |
| 004 | Consolidate and stabilize main | P1 | L | 001, 002, 003 | IN PROGRESS |

Plans 001–003 were implemented on sibling worktrees and their patch-equivalent
changes are already present in local `main`. Plan 004 preserves the sole unique
crispness-diagnosis work, corrects its shared lifecycle/evaluation seams, and
promotes one verified mainline. Remote publication and branch/worktree deletion
remain separately gated operations.

## Findings covered

- Plan 001: faithful resume, accumulation-aware codebook entropy, lean checkpoints.
- Plan 002: text/dataset/VFM revision identity, safe cache loading, text memory use.
- Plan 003: CI coverage, CLI validation, CodeQL/Dependabot files, stale docs.
- Plan 004: branch reconciliation, durable schedule/non-finite semantics,
  effective-batch quantizer diagnostics, FSQ efficiency, FID/probe provenance,
  complete boundary validation, and stable-main promotion.

## Findings considered and deferred

- Scaling the caption cache to sharded or memory-mapped storage is deferred: it
  is a direction item rather than a demonstrated failure on Imagewoof.
- Productionizing `imagegen/models/unified.py` is deferred until the image-only
  experiment lifecycle is reproducible.
