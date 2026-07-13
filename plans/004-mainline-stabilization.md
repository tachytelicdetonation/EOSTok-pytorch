# Plan: Consolidate and Stabilize Main

## Metadata
- created: 2026-07-13T01:20:11Z
- modified: 2026-07-13T01:20:11Z
- sessions: 019f58ea-7e5b-7000-96e4-9a6bf5462f97
- commits: `b40e1b93add92192b9bd75dd565150fb0c109a6d` (planning base)
- refs: `plans/001-training-lifecycle.md`, `plans/002-external-artifacts.md`, `plans/003-ci-validation-docs.md`, `docs/architecture.md`, `agent://BranchDossier`

## Purpose
Produce one authoritative, verified `main` branch that contains every valuable local change exactly once, preserves the current crispness-diagnosis work recoverably, fixes all six confirmed mainline defect classes, and leaves obsolete topic branches safe to remove only after a separate destructive-cleanup decision.

## Problem
Local `main` already contains patch-equivalent copies of the artifact, training, and CI audit branches, but those historical branches and worktrees remain visible. The only unique work is an uncommitted crispness-diagnosis stack based directly on `main`. That stack adds useful quantizer diagnostics, FSQ, staged reconstruction initialization, probes, recipes, and documentation, but it also exposes or introduces correctness, observability, performance, validation, and provenance defects. Blind merges would duplicate commits; accepting the dirty tree unchanged would make an unstable mainline.

## Solution
Use `main` as the sole source of truth and `stabilize/main` as the temporary integration line. First preserve the dirty crispness tree on a dedicated `preserve/crispness-diagnosis` snapshot branch with parent exactly `b40e1b9`, recording its commit, tree, and path manifests. The snapshot is a rollback anchor and content donor, not an integration-quality commit: apply its baseline-relative patch to the clean integration worktree without importing the snapshot commit, then commit only corrected logical components. Never merge the patch-equivalent audit branches. Fix the six defect classes at their owning boundaries, add behavioral regressions, reconcile the research evidence and docs, then run complete offline verification and independent reviews against one exact candidate SHA. Advance local `main` with `--ff-only` only after the final audit verdict is SHIP. Push `main` only as a fast-forward. Removing worktrees or deleting local/remote branches is a final, separately approved destructive action.

The organizing invariant is: **a reported optimizer step is one successful update under a durable schedule horizon, and every persisted or reported research artifact carries enough identity to reproduce or reject its reuse.**

## State and ownership
- Authoritative code and history: local `main`, then `origin/main` after a verified fast-forward push.
- Temporary integration state: `stabilize/main` in `/Users/tanmaydeshmukh/Documents/ImageGen-worktrees/integration`.
- Unique uncommitted source: `/Users/tanmaydeshmukh/Documents/ImageGen` on `codex/crispness-diagnosis`; preserve it before integration and never reset/stash it destructively.
- Historical audit branches: evidence only. Their patches are already in `main`; they are not merge inputs.
- Execution state: this plan file. Status markers and evidence are updated when each transition occurs.
- Generated probe output: local ignored data under `artifacts/`, `runs/`, caches, and checkpoints; never Git source.

## Relevant files
- existing: `imagegen/training/train_loop.py` — schedule budget, accumulation, optimizer transitions, metrics, and CLI controls.
- existing: `imagegen/training/checkpoint.py` — checkpoint versioning, durable resume metadata, and reconstruction warm start.
- existing: `imagegen/models/quantizer.py` — IBQ/FSQ capabilities and sufficient codebook statistics.
- existing: `imagegen/models/imagegen.py` — quantizer factory and model diagnostic boundary.
- existing: `imagegen/objectives/criterion.py` — objective scalar metrics.
- existing: `imagegen/cli/eval.py` — real-image FID cache ownership and provenance.
- existing: `imagegen/cli/sample.py` — CFG boundary validation.
- existing: `imagegen/config.py` — authoritative YAML validation.
- existing: `imagegen/experiments/crispness_probe.py` — probe controls and run identity.
- existing: `imagegen/experiments/pretrained_tokenizer_probe.py` — external control provenance.
- existing: `imagegen/experiments/e2e_config_smoke.py` — CUDA-only full-config verification surface.
- existing: `tests/test_training.py` — lifecycle and exact-resume regressions.
- existing: `tests/test_smoke.py` — full-model quantizer and conditioning contracts.
- existing: `tests/test_cli.py` — fail-before-artifact CLI validation.
- existing: `tests/test_artifacts.py` — configuration and provenance validation.
- new from preserved work: `tests/test_quantizer_metrics.py` — hard/soft quantizer behavior.
- new from preserved work: `configs/imagewoof_256_e2e_ibq.yaml`, `configs/imagewoof_256_e2e_fsq.yaml` — matched long-run recipes.
- new from preserved work: `docs/crispness-diagnosis.md` — evidence and staged workflow.
- new: focused evaluation/probe tests if existing test modules cannot express those contracts without coupling.

## Explicit exclusions
- Do not merge or cherry-pick `codex/audit-artifacts`, `codex/audit-training`, `codex/audit-ci-docs`, or `codex/audit-remediation`.
- Do not commit generated PNG, JSONL, W&B, checkpoint, cache, egg-info, `runs/`, or `artifacts/` contents.
- Do not rewrite, squash, force-push, or delete history as part of stabilization.
- Do not claim CUDA/full-objective verification on this non-CUDA workstation.
- Do not redesign the model architecture, replace PatchGAN/DINO/Qwen, add dependencies, or productionize `UnifiedStream`.
- Do not delete branches or worktrees without the final explicit cleanup decision.

## Plan package deviation
Fable/oracle planning and final audit were required by the lifecycle protocol but the harness reported `Unknown agent "oracle"`. The driver therefore owns the plan, uses the completed read-only branch dossier plus a code-architect plan critique, and substitutes independent code-reviewer, silent-failure, simplification, and adversarial review gates. This deviation must remain visible in final evidence.

## Orchestration and output bars

### Driver-owned work
The driver owns branch state, source-of-truth decisions, snapshot and baseline-relative patch application, shared-core edits, integration, all commands, conflict resolution, plan status, main fast-forward, and remote push. These are not delegated because they share mutable Git state or cross-subsystem contracts.

**Output bar:** every state transition has a recorded SHA or command result; no destructive operation is inferred from a clean-looking tree.

### Read-only branch dossier
Completed by `scout` at `agent://BranchDossier`.

**Output bar:** every local branch classified by ancestry/patch equivalence; every unique dirty file assigned retain/revise/reject; exact file:line evidence for merge blockers.

### Plan critique
A `code-architect` reviews this consolidation contract while the driver authors it.

**Delegation prompt:**
> Review the consolidation contract in `agent://BranchDossier`: `main` is the sole source of truth; audit branches are patch-equivalent and must not be merged; dirty crispness work is the only unique work; integration occurs on `stabilize/main`; main advances only by fast-forward after tests and adversarial review; branch deletion is separately gated. Identify missing rollback, provenance, acceptance, and stop conditions. Return a corrected phase order and mechanically checkable additions. State whether a snapshot commit is the safest preservation mechanism.

**Output bar:** concrete, repository-specific corrections; no generic Git advice; every proposed gate can be checked by a command or behavioral test.

### Post-implementation simplification
Use `code-simplifier` only on the stabilization diff after behavior passes.

**Delegation prompt:**
> Review only the diff from `b40e1b9` to `stabilize/main`. Preserve all tested behavior. Remove accidental complexity, duplicated validation or metric code, and speculative abstractions. Do not alter Git history, plans, generated artifacts, public behavior, or tests except where simplification requires a direct expectation update. Return exact edits and focused verification.

**Output bar:** lower or equal conceptual surface; no new dependency; no weakened invariant or removed behavioral assertion.

### Silent-failure review
Use `silent-failure-hunter` after non-finite handling, cache invalidation, and experiment provenance are implemented.

**Delegation prompt:**
> Inspect the stabilization diff for silent failures, especially generator/discriminator non-finite handling, optimizer-step accounting, FID real-cache mismatch behavior, resume metadata compatibility, probe output reuse, and external-control provenance. Report only concrete defects with file:line evidence and an observable failure scenario.

**Output bar:** every finding is reproduced or supported by direct control flow; each is fixed or explicitly rebutted before final review.

### Adversarial review
Use an independent reviewer after complete tests.

**Delegation prompt:**
> Adversarially review `b40e1b9..stabilize/main` against `plans/004-mainline-stabilization.md`. Try to falsify each acceptance criterion. Focus on schedule/resume equivalence, partial accumulation, both optimizer failure paths, effective-batch statistics, FSQ prepass elimination, FID provenance, boundary validation, checkpoint compatibility, experiment identity, generated-artifact exclusion, and branch-history safety. Return only high-confidence ship blockers with file:line evidence and the missing test or correction.

**Output bar:** no unresolved HIGH/MED correctness finding; every reported blocker is fixed and reverified or rebutted with command/test evidence.

## Phases
Execute in order, top to bottom. Markers: `[ ]` idle · `[wip]` in progress · `[x]` done · `[f]` failed.

### [wip] Phase 0: Preserve and reconcile branch state
Create recoverable evidence before changing integration history.
- [ ] Capture the baseline, local/remote tips, worktree mappings, and pre-snapshot status. Require local `main` to remain exactly `b40e1b93add92192b9bd75dd565150fb0c109a6d`; STOP on unexplained movement.
- [ ] Reconfirm `git log --cherry-pick --right-only --no-merges main...<branch>` is empty for every artifact/training/CI audit branch and that remediation shares `main` exactly.
- [ ] In the original dirty worktree, switch the worktree to a dedicated `preserve/crispness-diagnosis` branch at the baseline, stage an explicit intended-source manifest, exclude generated/ignored content, and create one non-shippable snapshot commit without altering file contents.
- [ ] Record the snapshot commit, parent, tree hash, included manifest, excluded manifest, and pre-snapshot inventory here. Require the snapshot parent to equal the baseline and confirm the original worktree is clean afterward.
- [ ] In the clean integration worktree, apply only the snapshot's baseline-relative patch as uncommitted content. Do not merge or cherry-pick the snapshot commit and do not restore snapshot files after lifecycle fixes begin.
- [ ] Confirm the applied path/content manifest matches the snapshot and that no generated path entered the snapshot or integration diff.

Testing strategy — do not exit the phase until every command passes:
- [ ] `git log --cherry-pick --right-only --no-merges main...<historical-branch>` for each audit branch — empty output proves no unique audit patch.
- [ ] Snapshot parent/tree/path-manifest checks — the rollback anchor is complete, based exactly on `b40e1b9`, and contains no generated source.
- [ ] `git diff --check b40e1b9` in the integration worktree — applied donor content has no patch-hygiene errors.
- [ ] `git status --short --branch` in both original and integration worktrees — original is clean and integration contains only the plan plus intentional donor content.

### [ ] Phase 1: Define durable training lifecycle semantics
Fix the core schedule/update source of truth before validating long-run recipes.
- [ ] Separate the immutable schedule horizon from an invocation stop boundary. Keep `--max-steps` positive and schedule-defining; add an explicit stop-at/stop-after mechanism for interruption tests rather than changing the horizon on resume.
- [ ] Derive epoch training from total available microbatches, carrying accumulation across epoch boundaries and handling the final partial effective batch explicitly instead of multiplying a per-epoch floor or forcing an overrun.
- [ ] Persist resolved schedule horizon, accumulation, and microbatch budget in versioned checkpoint metadata. Exact resume requires stored horizon metadata and rejects a conflicting invocation before any update or artifact rewrite. Older checkpoints lacking a horizon are rejected by default; an explicit `--allow-inexact-resume` compatibility override may warn and use the current resolved horizon, but must never be labeled exact.
- [ ] Make `step` count only successful generator optimizer updates. On a non-finite generator or discriminator loss/gradient, do not update parameters or advance the success counter; fail loudly with optimizer and step identity rather than silently finishing.
- [ ] Apply finite checks to both optimizers before their respective `step()` calls. Preserve generator clipping behavior; do not silently introduce discriminator clipping as a policy change.
- [ ] Replace the constant-LR resume integration fixture with a nonconstant schedule and explicit interruption boundary; add non-divisible and `grad_accum > len(loader)` budget tests.
- [ ] Add deterministic generator and discriminator non-finite regressions proving no successful step, EMA update, or poisoned parameter state is recorded.

Testing strategy — do not exit the phase until every command passes:
- [ ] `uv run --frozen --no-sync pytest -q tests/test_training.py` — schedule, interruption, checkpoint, accumulation, and both optimizer failure paths pass.
- [ ] A focused nonconstant-LR uninterrupted-versus-resumed test asserts exact equality for model, EMA, optimizers, criterion, adversary, data cursor, and RNG.
- [ ] A focused partial-accumulation test asserts consumed examples/microbatches and successful updates match the declared budget.

### [ ] Phase 2: Make quantizer statistics correct and efficient
Retain FSQ and hard/soft diagnostics without misleading or duplicated work.
- [ ] Give quantizers an explicit capability for whether an effective-batch assignment mean is required; IBQ requires it, FSQ does not.
- [ ] Gate the no-gradient assignment-statistics prepass on that capability so FSQ accumulation never performs the extra encoder pass.
- [ ] Expose detached sufficient statistics for hard counts, soft assignment sums, and token counts without retaining full probability tensors.
- [ ] Aggregate scalar objective metrics by effective-example weight and derive hard/soft perplexity and usage from combined sufficient statistics across every microbatch.
- [ ] Log nested-dropout behavior as an effective-step aggregate rather than only the final microbatch value.
- [ ] Preserve IBQ/FSQ gradient, hard-code decoding, dtype, and checkpoint behavior.

Testing strategy — do not exit the phase until every command passes:
- [ ] `uv run --frozen --no-sync pytest -q tests/test_quantizer_metrics.py tests/test_smoke.py::test_fsq_full_model_keeps_end_to_end_gradient_flow` — quantizer contracts and full-model FSQ gradients pass.
- [ ] A focused unequal-microbatch regression matches full-effective-batch hard counts, soft perplexity, usage, and weighted scalar metrics.
- [ ] A focused call-count regression proves FSQ never calls the assignment-statistics prepass while IBQ still does under accumulation.

### [ ] Phase 3: Make evaluation, configuration, and experiments provenance-safe
Reject invalid runs before loading artifacts and reject stale evidence before reuse.
- [ ] Add manifest-based identity for cached FID real images including dataset name/config/revision/split, image column, image size, channels, transform version, and target count. Rebuild on any mismatch or incomplete directory; write the manifest only after a complete dump.
- [ ] Validate positive `--max-steps`, finite documented CFG scale, recognized device/AMP modes, finite/nonnegative objective and regularizer weights, nonnegative gates, and all numeric experiment controls at parse/load boundaries.
- [ ] Add fail-before-artifact CLI tests for train/sample/eval controls and table-driven YAML validation tests for NaN, infinity, signs, booleans-as-integers, and unknown enums.
- [ ] Make crispness probe output run-identified. Refuse accidental append into an unrelated metrics stream; permit continuation only when stored provenance matches controls and input identity.
- [ ] Record immutable provenance for the pretrained tokenizer control: repository commit and checkpoint digest, plus dirty-repository status where available. Never copy credential material.
- [ ] Validate e2e smoke dimensions before checking CUDA so bad controls fail consistently on CPU CI.

Testing strategy — do not exit the phase until every command passes:
- [ ] `uv run --frozen --no-sync pytest -q tests/test_cli.py tests/test_artifacts.py` plus focused evaluation/probe tests — invalid boundaries fail early and cache/probe provenance behavior is deterministic.
- [ ] A two-config same-count FID-cache regression proves stale real images are rebuilt rather than reused.
- [ ] Loading every `configs/*.yaml` through `load_config` succeeds.

### [ ] Phase 4: Reconcile staged workflow and documentation
Make public guidance match verified behavior and keep experimental boundaries explicit.
- [ ] Retain strict encoder/decoder-only reconstruction initialization and its mutual exclusion with resume; verify quantizer and AR remain fresh.
- [ ] Correct the IBQ command that is described as introducing FSQ in `docs/crispness-diagnosis.md`.
- [ ] Update README/docs wording so codebook metrics explicitly mean effective-batch aggregates and probe/pretrained results name their provenance.
- [ ] Keep CUDA full-objective results labeled as previously observed external evidence; do not claim a local rerun.
- [ ] Update `plans/README.md` with plan 004 status and dependency order without rewriting the historical plans.
- [ ] Confirm `.gitignore` excludes generated experiment outputs and that no ignored output is tracked.

Testing strategy — do not exit the phase until every command passes:
- [ ] `uv run --frozen --no-sync pytest -q tests/test_training.py::test_reconstruction_initialization_loads_only_encoder_and_decoder` — staged initialization boundary remains strict.
- [ ] Focused documentation searches find no IBQ/FSQ contradiction or stale last-microbatch metric claim.
- [ ] `git diff --check b40e1b9..stabilize/main` — docs/config changes are clean.

### [ ] Phase 5: Simplify, verify, and adversarially review
Prove the consolidated behavior before touching `main`.
- [ ] Run code-simplifier on the stabilization diff; accept only behavior-preserving reductions and rerun affected focused tests.
- [ ] Run silent-failure review; fix or evidence-rebut every finding.
- [ ] Run the complete offline test, type, lock, config-load, and diff-hygiene gates.
- [ ] Run independent adversarial review against every acceptance criterion; fix and reverify every blocker.
- [ ] Record per-criterion evidence and final reviewer verdict in this plan.
- [ ] Record CUDA smoke as NOT RUN locally with the exact external commands required; this is an explicit external gate, not a failure hidden as success.

Testing strategy — do not exit the phase until every command passes:
- [ ] `uv lock --check` — lockfile and manifest agree.
- [ ] `uv run --frozen --no-sync pytest -q` — complete offline behavior suite passes.
- [ ] `uv run --frozen --no-sync pyrefly check` — zero type errors.
- [ ] Load every `configs/*.yaml` with `imagegen.config.load_config` — all shipped configurations satisfy the boundary contract.
- [ ] `git diff --check b40e1b9..stabilize/main` — final patch has no whitespace errors.
- [ ] `git status --short --branch` — integration tree is clean except truthful plan status changes that are committed before promotion.

### [ ] Phase 6: Promote stable main and prepare cleanup
Advance the source of truth without rewriting history.
- [ ] Before exact-SHA gating, commit all implementation, documentation, and plan evidence accumulated through Phase 5. Confirm `stabilize/main` contains every accepted snapshot path/hunk as corrected logical commits while the preservation snapshot remains outside integration history.
- [ ] Capture `CANDIDATE=$(git rev-parse stabilize/main)`, rerun the complete offline gate and final adversarial review against that exact SHA, and make no content edit afterward. Store the final exact-SHA verdict in session/reviewer evidence rather than mutating the reviewed tree.
- [ ] Verify local `main` remains at the recorded baseline and `git merge-base --is-ancestor main "$CANDIDATE"` succeeds before promotion.
- [ ] Advance local `main` using `git merge --ff-only stabilize/main` from a clean worktree.
- [ ] Fetch `origin` immediately before publication; STOP if fetched `origin/main` is not the recorded remote tip or is not an ancestor of `CANDIDATE`.
- [ ] Push `main` only if the update is a fast-forward to the exact reviewed `CANDIDATE`; never force push.
- [ ] Require `git rev-parse stabilize/main` still equals `CANDIDATE`, then re-run branch containment/patch-equivalence checks against promoted `main`.
- [ ] Record rollback: before promotion, abandon integration while retaining the snapshot; after a published promotion, revert logical candidate commits in reverse order rather than rewriting `main`, then rerun the stable CPU gate.
- [ ] Present the exact clean worktrees and obsolete branches eligible for deletion. Obtain the explicit destructive-cleanup decision before removing any worktree or deleting any local/remote branch.

Testing strategy — do not exit the phase until every command passes:
- [ ] `git rev-parse main stabilize/main` — both resolve to the same final commit after promotion.
- [ ] `git merge-base --is-ancestor origin/main main` — remote history is contained before push; after push, `git rev-parse origin/main main` matches.
- [ ] `git cherry main <historical-branch>` for each remaining topic branch emits only `-` lines or no lines — no unique source is stranded.
- [ ] `git log --merges b40e1b9..main` — no merge commit entered the stabilization history.
- [ ] `git status --short --branch` in the retained main worktree is clean.

## Validation
The plan is complete only when every criterion below is evidenced:
- [ ] **Branch preservation:** the original dirty tree has a recorded snapshot commit, parent, tree, and path manifests; no reset/stash discarded it; every historical branch is patch-equivalent to or contained by final `main`, or is explicitly retained with a named unique commit.
- [ ] **No duplicate integration:** none of the four audit/remediation branches or the preservation snapshot commit was merged or cherry-picked during this plan; the snapshot was used only as a baseline-relative content donor.
- [ ] **Training budget:** nonconstant-LR uninterrupted and interrupted/resumed runs are exactly state-equal under one persisted horizon; non-divisible and oversized accumulation budgets consume the declared work.
- [ ] **Successful-step invariant:** generator and discriminator non-finite tests prove no failed update increments the successful-step counter, updates EMA, or poisons parameters silently.
- [ ] **Effective-batch observability:** hard/soft codebook and scalar metrics match combined sufficient statistics across unequal microbatches.
- [ ] **FSQ efficiency:** a call-count test proves no FSQ assignment-statistics encoder prepass under `grad_accum > 1`.
- [ ] **FID provenance:** a same-count/different-identity test forces real-cache rebuild; incomplete caches are never treated as valid.
- [ ] **Boundary validation:** invalid CLI, YAML, and experiment controls fail before artifact/model/dataset loading.
- [ ] **Experiment provenance:** probe continuation requires matching run identity; pretrained control output includes repository commit and checkpoint digest.
- [ ] **Generated artifact exclusion:** final tracked diff contains no `artifacts/`, `runs/`, cache, checkpoint, W&B, PNG, JSONL output, egg-info, or Python cache content.
- [ ] **Offline quality gate:** lock check, complete pytest, Pyrefly, all-config load, and diff check pass.
- [ ] **Review gate:** simplifier introduces no behavior change; silent-failure and adversarial reviews have no unresolved HIGH/MED blocker.
- [ ] **Promotion gate:** final review verdict is SHIP; local `main` advances by fast-forward only; remote update, if performed, is fast-forward only.
- [ ] **Exact-SHA evidence:** complete offline tests and independent review name the same candidate SHA; `BASE..CANDIDATE` contains no merge commit; candidate mutation invalidates and reruns both gates.
- [ ] **Cleanup gate:** no worktree or branch is deleted without the explicit final cleanup decision.

## Stop conditions
- A historical branch has a unique `+` patch from `git cherry main <branch>` not represented in the dossier.
- Any linked historical worktree is dirty with source changes.
- Snapshot staging includes generated, ignored, sensitive, or unexplained files.
- Applying the snapshot's baseline-relative patch conflicts or its resulting path/content manifest differs from the recorded snapshot.
- Current local or remote `main` moves during integration.
- Checkpoint compatibility cannot be preserved or clearly downgraded with an explicit warning.
- A failed optimizer update cannot be made observable without changing the declared successful-step semantics.
- Full offline verification fails for an external/GPU reason that cannot be isolated from CPU contracts.
- Adversarial review returns an unresolved correctness blocker.
- Promotion would require a merge commit, rebase of user work, force push, or history deletion.
- Tests or review evidence cannot be bound to one unchanged candidate SHA, or `origin/main` changes after the pre-publication fetch.

## Open questions
- Branch/worktree deletion is intentionally unresolved until final evidence. Default: retain all obsolete refs and worktrees rather than delete without explicit approval.
- CUDA full-objective smoke cannot run locally. Default: make CPU validation complete, record the exact external CUDA commands, and do not block local main promotion solely on unavailable hardware unless an offline test exposes GPU-specific uncertainty.
- Remote push is authorized by the stabilization goal only after SHIP and fast-forward checks. Default: push `main`; never delete remote topic branches in the same action.
- Rollback policy: retain the preservation snapshot through publication. Before promotion, discard only the disposable integration line; after a published promotion, revert logical commits rather than rewriting public history.

## Amendments
Append-only history of changes after first execution; newest last.
- 2026-07-13T01:20:11Z — Initial executable plan authored from the branch dossier after the required Fable/oracle agent was unavailable.
- 2026-07-13T01:23:18Z — Incorporated the code-architect critique: made the snapshot preservation-only, prohibited importing its commit, added exact-SHA evidence invalidation, stronger patch-equivalence checks, manifests, and rollback gates.
- 2026-07-13T01:23:18Z — Tightened exact-resume compatibility and promotion: legacy horizons require an explicit inexact override, final evidence precedes candidate capture, and origin is fetched and revalidated immediately before the exact-SHA fast-forward push.
