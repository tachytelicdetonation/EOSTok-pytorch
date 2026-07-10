# Plan 002: Pin and harden external artifacts

> **Executor instructions**: Work only in the assigned isolated worktree. Follow
> the steps, verify every external revision from authoritative metadata, and do
> not invent commit IDs. Do not update `plans/README.md`.
>
> **Drift check**: `git diff --stat 4e3b5c6..HEAD -- imagegen/config.py imagegen/text imagegen/objectives/vfm.py configs tests`

## Status

- **Priority**: P1
- **Effort**: M
- **Risk**: LOW
- **Depends on**: none
- **Category**: security, correctness, performance
- **Planned at**: `4e3b5c6`, 2026-07-09

## Why this matters

Cached caption features can be trained against one mutable text-encoder revision
and later sampled with another. The active VFM path executes an unpinned Torch
Hub default branch. Cache loading also relies on a PyTorch-version-dependent
`weights_only` default, and Qwen encoding asks every layer's hidden state even
though it consumes `last_hidden_state`.

## Current state

- `TextConfig.revision` and `DataConfig.revision` default to `None`; the shipped
  Imagewoof configs do not set them.
- `text/cache.py:147-155` records `encoder_commit` but does not enforce it.
- `objectives/vfm.py:55` calls
  `torch.hub.load("facebookresearch/dinov2", model_name)` with no ref.
- `text/cache.py:104` calls `torch.load(path, map_location="cpu")` without an
  explicit `weights_only=True`; the package supports Torch 2.4+.
- `text/conditioner.py:314-335` requests `output_hidden_states=True` but normally
  returns `last_hidden_state`.

## Commands

| Purpose | Command | Expected |
|---|---|---|
| Focused tests | `PYTHONPATH=$PWD /Users/tanmaydeshmukh/Documents/ImageGen/.venv/bin/python tests/test_artifacts.py` | exit 0 |
| Smoke | `PYTHONPATH=$PWD /Users/tanmaydeshmukh/Documents/ImageGen/.venv/bin/python tests/test_smoke.py` | all pass |
| Typecheck | `/Users/tanmaydeshmukh/Documents/ImageGen/.venv/bin/pyrefly check` | 0 errors |
| Hygiene | `git diff --check` | exit 0 |

## Scope

**In scope**:
- `imagegen/config.py`
- `imagegen/text/cache.py`
- `imagegen/text/conditioner.py`
- `imagegen/objectives/vfm.py`
- `configs/imagewoof_64.yaml`
- `configs/imagewoof_256.yaml`
- `tests/test_artifacts.py` (create)
- `tests/test_smoke.py` only for compatible existing assertions

**Out of scope**:
- Training-loop/checkpoint format changes.
- CI workflows, docs, and command-line argument validation.
- Switching to a different text model, dataset, or VFM family.

## Git workflow

- Branch: `codex/audit-artifacts`
- One commit: `Pin and harden external artifacts`
- Do not push or merge.

## Steps

### 1. Add focused failing tests

Cover explicit safe cache loading, config validation of mutable external IDs,
cache-key changes when revisions change, Torch Hub calls containing a verified
ref, and text encoding that does not request all hidden states on the common
`last_hidden_state` path. Mock network/model construction; tests must stay offline.

**Verify**: focused tests fail before implementation and pass after it.

### 2. Resolve and pin current external revisions

Use Hugging Face metadata to resolve immutable commits for the configured Qwen
model and Imagewoof dataset. Use GitHub metadata for the DINOv2 source revision.
Write the verified identifiers into both shipped Imagewoof configs. Extend
`VFMConfig` with the minimal explicit repo/ref fields and load that ref. Keep
`trust_remote_code: false` for Hugging Face.

**Verify**: config load tests assert the exact non-empty revisions and the mocked
Hub call includes the pinned ref.

### 3. Enforce artifact identity at config/cache boundaries

Reject cache-enabled non-tiny configs that omit model or dataset revisions.
Include every resolved identity field in the cache key and metadata. Validate
the stored resolved encoder commit when it is present and a configured revision
exists. Error messages must name the config field and remediation without
including sensitive values.

**Verify**: missing-revision tests fail clearly; changing either revision changes
the cache path; existing fingerprint tests still pass.

### 4. Make deserialization and encoding explicit

Pass `weights_only=True` to `torch.load` and validate payload shape/types before
constructing `CaptionFeatureCache`. Stop requesting `output_hidden_states` on the
normal encoder call; consume `last_hidden_state` as the `AutoModel` contract. If
a compatibility fallback is retained, it must be a deliberate second call only
for an encoder that lacks the standard field.

**Verify**: focused mocks assert kwargs and malformed cache payloads fail safely.

## Done criteria

- [ ] Shipped configs pin immutable dataset, text-model, and VFM revisions.
- [ ] Cache-enabled mutable configs are rejected early.
- [ ] Cache loading explicitly uses `weights_only=True` and validates schema.
- [ ] Common text encoding no longer returns every layer's hidden state.
- [ ] Focused tests, smoke, Pyrefly, and hygiene pass.
- [ ] No out-of-scope files changed.

## STOP conditions

- An immutable revision cannot be verified from the authoritative service.
- The configured Qwen AutoModel does not provide `last_hidden_state`.
- `weights_only=True` cannot load the repository's own cache payload format.
- The fix would require changing checkpoint/training-loop files.

## Maintenance notes

Any future external model/dataset must add its immutable identity to both config
and cache/checkpoint provenance. A model name is not a reproducible identity.
