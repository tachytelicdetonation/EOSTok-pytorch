# Plan 001: Make training accumulation and resume exact

> **Executor instructions**: Work only in the assigned isolated worktree. Follow
> every step and run every verification. Stop instead of improvising if an exact,
> memory-bounded accumulation implementation is not possible in scope. Do not
> update `plans/README.md`; the reviewer owns it.
>
> **Drift check**: `git diff --stat 4e3b5c6..HEAD -- imagegen/training imagegen/models/quantizer.py imagegen/models/imagegen.py imagegen/objectives/criterion.py tests`

## Status

- **Priority**: P1
- **Effort**: L
- **Risk**: MED
- **Depends on**: none
- **Category**: correctness, performance, tests
- **Planned at**: `4e3b5c6`, 2026-07-09

## Why this matters

The 256px run uses four micro-batches per optimizer step. The quantizer currently
computes the batch-usage entropy separately on each micro-batch, so it is not the
same objective as batch 32. Periodic checkpoints also store the just-completed
step as the next step, while omitting RNG/data-cursor state. Finally, every
checkpoint writes frozen LPIPS and VFM backbones through `criterion.state_dict()`.

## Current state

- `imagegen/models/quantizer.py:51-55` computes `avg_p = flat.mean(0)` inside one
  micro-batch and folds it into `entropy_loss`.
- `imagegen/training/train_loop.py:259-286` immediately backpropagates each
  micro-batch loss divided by `accum`.
- `imagegen/training/train_loop.py:204-224` stores model/optimizer state and
  `step`, but no format version, config snapshot, RNG state, epoch, or batch cursor.
- `imagegen/training/train_loop.py:345-348` saves before incrementing `step`.
- `imagegen/training/train_loop.py:208` serializes the entire criterion, including
  registered frozen modules from `objectives/losses.py` and `objectives/vfm.py`.
- Preserve the domain boundary in `CONTEXT.md`: criterion owns cooperative
  generator terms; the adversary remains a sibling with its own optimizer.

## Commands

| Purpose | Command | Expected |
|---|---|---|
| Focused tests | `PYTHONPATH=$PWD /Users/tanmaydeshmukh/Documents/ImageGen/.venv/bin/python tests/test_training.py` | exit 0 |
| Smoke | `PYTHONPATH=$PWD /Users/tanmaydeshmukh/Documents/ImageGen/.venv/bin/python tests/test_smoke.py` | all smoke tests passed |
| Typecheck | `/Users/tanmaydeshmukh/Documents/ImageGen/.venv/bin/pyrefly check` | 0 errors |
| Hygiene | `git diff --check` | exit 0 |

## Scope

**In scope**:
- `imagegen/training/train_loop.py`
- `imagegen/training/checkpoint.py`
- `imagegen/models/quantizer.py`
- `imagegen/models/imagegen.py`
- `imagegen/objectives/criterion.py`
- `tests/test_training.py` (create)
- `tests/test_smoke.py` only if an existing helper must be reused

**Out of scope**:
- Text-cache identity and Torch Hub loading.
- CLI/config validation and GitHub workflows.
- Changing published loss weights or model architecture.

## Git workflow

- Branch: `codex/audit-training`
- One commit: `Fix training lifecycle invariants`
- Do not push, merge, or edit the operator's main worktree.

## Steps

### 1. Add characterization tests first

Create `tests/test_training.py` as a directly runnable test module. Cover:

1. Accumulated entropy loss and gradients match a single full batch for unequal
   probability distributions across micro-batches.
2. A checkpoint written after optimizer step N resumes at N+1, never N.
3. Python, Torch, CUDA-when-present, and data-stream state round-trip.
4. Old checkpoints containing only `step` remain loadable with explicitly
   documented legacy semantics.
5. New criterion checkpoint state excludes frozen `perceptual.lpips.*` and
   `vfm.vfm.*` entries while retaining trainable projector/calibration state;
   old full criterion states remain loadable.

**Verify**: run the focused test command; the new regression tests should fail
for the intended reasons before implementation and pass afterward.

### 2. Make batch entropy exact under accumulation without retaining full graphs

Keep `accum=1` numerically equivalent. For `accum>1`, use a memory-bounded
two-pass or mathematically equivalent sufficient-statistic approach:

- Collect the effective-batch mean assignment probability without gradients.
- During normal micro-batch forwards, use that fixed mean to construct a
  linearized global-entropy term whose gradient equals the full-batch gradient.
- Preserve the exact scalar metric with a detached value correction.
- Do not concatenate full image/model activation graphs across micro-batches.
- Equal-size micro-batches are guaranteed by the training loader's `drop_last`;
  validate or correctly weight unequal sizes in public helpers.

Expose only the smallest necessary API through `IBQQuantizer`/`ImageGen`.

**Verify**: the full-batch-versus-accumulated value and gradient test passes to
`atol=1e-6, rtol=1e-5`, and the smoke suite stays green.

### 3. Define checkpoint `step` as the next optimizer step

Add a versioned checkpoint payload. Increment completed-step state before
periodic save/sample decisions or pass `next_step` explicitly so a periodic
checkpoint never repeats an update. Store a config snapshot/fingerprint and
restore Python/Torch/CUDA RNG state. Use a dedicated deterministic loader
generator plus epoch/batch cursor; on resume, reconstruct and fast-forward the
iterator so `num_workers=0` is exact and multi-worker behavior is deterministic.
Write checkpoints atomically via a temporary sibling file plus `os.replace`.

Do not reject legacy checkpoints. Make their weaker semantics explicit in code
and tests instead of guessing whether a legacy `step` came from a final or
periodic save.

**Verify**: a tiny interrupted run and uninterrupted run finish with identical
model/optimizer/EMA states under `num_workers=0`.

### 4. Save only owned/trainable criterion state

Add checkpoint helpers that omit reproducible frozen LPIPS/VFM backbone weights
but keep all trainable criterion parameters and buffers required for exact
resume. Loading must accept both old full states and new filtered states, while
still rejecting unrelated missing/unexpected keys.

**Verify**: focused state-key tests pass and a legacy full state loads.

## Done criteria

- [ ] Focused tests prove full-batch/accumulated entropy value and gradient parity.
- [ ] Interrupted and uninterrupted tiny runs match under the documented test setup.
- [ ] Periodic checkpoints resume at the next optimizer step.
- [ ] New checkpoints omit frozen VFM/LPIPS backbone keys and load legacy states.
- [ ] Smoke, Pyrefly, and `git diff --check` pass.
- [ ] No out-of-scope files changed.

## STOP conditions

- Exact entropy requires retaining every micro-batch's full autograd graph.
- Resume fidelity requires changing dataset sample semantics outside the scoped files.
- Filtering criterion state would drop trainable LPIPS/VFM parameters.
- Existing smoke behavior or legacy checkpoint loading cannot be preserved.

## Maintenance notes

Future losses that depend on batch-wide statistics must use the same effective-
batch boundary rather than silently reverting to micro-batch semantics. Reviewers
should scrutinize step naming (`next_step` versus `completed_step`) and ensure no
large frozen subtree returns to checkpoint payloads.
