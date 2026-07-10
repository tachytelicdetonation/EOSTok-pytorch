# ImageGen Audit Remediation Plans

Generated on 2026-07-09 against commit `4e3b5c6`. Executors work in isolated
worktrees; the reviewer owns this index and integration.

## Execution order and status

| Plan | Title | Priority | Effort | Depends on | Status |
|---|---|---:|---:|---|---|
| 001 | Make training accumulation and resume exact | P1 | L | - | DONE (reviewed at `084af91`) |
| 002 | Pin and harden external artifacts | P1 | M | - | DONE (reviewed at `4d3c458`) |
| 003 | Establish complete CI, validation, and operational docs | P1 | M | - | DONE (reviewed at `5b24016`) |

The plans may execute in parallel because their source scopes do not overlap.
After review, an integration executor will combine the approved commits and run
the full suite. External GitHub repository rename/protection/settings remain a
separate operator-approved action because they mutate the public remote.

## Findings covered

- Plan 001: faithful resume, accumulation-aware codebook entropy, lean checkpoints.
- Plan 002: text/dataset/VFM revision identity, safe cache loading, text memory use.
- Plan 003: CI coverage, CLI validation, CodeQL/Dependabot files, stale docs.

## Findings considered and deferred

- Scaling the caption cache to sharded or memory-mapped storage is deferred: it
  is a direction item rather than a demonstrated failure on Imagewoof.
- Productionizing `imagegen/models/unified.py` is deferred until the image-only
  experiment lifecycle is reproducible.
