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

### [x] Phase 0: Preserve and reconcile branch state
Create recoverable evidence before changing integration history.
- [x] Capture the baseline, local/remote tips, worktree mappings, and pre-snapshot status. Local `main` remained `b40e1b93add92192b9bd75dd565150fb0c109a6d`; recorded remote tip: `af0f043`.
- [x] Reconfirm `git log --cherry-pick --right-only --no-merges main...<branch>` is empty for every artifact/training/CI audit branch and that remediation shares `main` exactly.
- [x] In the original dirty worktree, create `preserve/crispness-diagnosis`, stage the explicit 18-path intended-source manifest, exclude generated/ignored content, and create the non-shippable snapshot without altering file contents.
- [x] Snapshot: commit `9a48949`, parent `b40e1b93add92192b9bd75dd565150fb0c109a6d`, tree `8a15f71caacb91142b6358a04a729b5facceb40d`. Included: the 18 staged source/config/doc/test paths reported by `git diff --cached --name-status`; excluded: ignored/generated `artifacts/`, `runs/`, caches, checkpoints, W&B, PNG/JSONL, egg-info, and Python caches. Original worktree is clean.
- [x] Apply `git diff b40e1b9 9a48949 --binary` as uncommitted donor content in the integration worktree. The preservation commit was not merged or cherry-picked.
- [x] Confirm the integration status reproduces the original 10 modified and 5 untracked logical path groups plus this committed plan; no generated path entered either tree.

Testing strategy — do not exit the phase until every command passes:
- [x] `git log --cherry-pick --right-only --no-merges main...<historical-branch>` — empty for artifact, training, CI, and remediation branches.
- [x] Snapshot parent/tree/path-manifest checks — exact baseline parent, recorded tree, 18 intended paths, and `git ls-tree -r --name-only 9a48949 artifacts runs` returned empty.
- [x] `git diff --check b40e1b9` in the integration worktree — passed.
- [x] `git status --short --branch` — preservation worktree clean; integration contains only plan plus intentional donor content.

### [x] Phase 1: Define durable training lifecycle semantics
Fix the core schedule/update source of truth before validating long-run recipes.
- [x] Separate immutable `--max-steps` horizon from invocation-only `--stop-after`; both require positive integers.
- [x] Derive epoch training from total microbatches and execute an explicit final partial accumulation step.
- [x] Persist `TrainingSchedule` in checkpoint version 3. Exact resume rejects horizon mismatch; version 2/legacy requires explicit `--allow-inexact-resume`.
- [x] Make `step` count only successful generator optimizer updates; non-finite loss/gradients fail loudly.
- [x] Validate generator and discriminator gradients before either optimizer update; preserve generator clipping without adding discriminator clipping.
- [x] Use a nonconstant LR resume fixture with one immutable horizon and explicit interruption; cover non-divisible and oversized accumulation.
- [x] Add deterministic generator/discriminator non-finite regressions proving parameters, optimizers, and EMA remain unchanged.

Testing strategy — do not exit the phase until every command passes:
- [x] `uv run --frozen --no-sync pytest -q tests/test_training.py` — 16 passed in 6.54s.
- [x] Nonconstant-LR 4-step uninterrupted vs 2-step interruption/resume asserts exact nested equality, including persisted schedule.
- [x] Schedule regression proves `[2, 2, 1]` microbatch carry and `grad_accum > len(loader)` final-step behavior.

### [x] Phase 2: Make quantizer statistics correct and efficient
Retain FSQ and hard/soft diagnostics without misleading or duplicated work.
- [x] Add the explicit `requires_effective_batch_statistics` quantizer capability: true for IBQ, false for FSQ.
- [x] Route the detached assignment prepass through `effective_assignment_mean`; FSQ returns without an encoder call.
- [x] Expose detached `CodebookStatistics` containing hard counts, soft sums, and token count.
- [x] Aggregate scalar metrics by effective-example weight and derive hard/soft codebook metrics from combined sufficient statistics.
- [x] Log example-weighted `k_mean` instead of the final microbatch's keep length.
- [x] Preserve IBQ/FSQ local metrics, gradient flow, hard-code decoding, and model checkpoint fields.

Testing strategy — do not exit the phase until every command passes:
- [x] Focused quantizer, FSQ full-model, and lifecycle command — 21 passed in 6.28s.
- [x] Unequal-microbatch regression matches combined hard counts, soft distribution, weighted scalar metrics, and keep length.
- [x] Prepass regression proves zero FSQ calls and one call per IBQ microbatch.

### [x] Phase 3: Make evaluation, configuration, and experiments provenance-safe
Reject invalid runs before loading artifacts and reject stale evidence before reuse.
- [x] Add atomic manifest identity for FID real images: complete data config, target count, and transform version; mismatch/incomplete directories are cleared and rebuilt.
- [x] Validate positive step controls, finite nonnegative CFG, device/AMP enums, all objective/regularizer values, channel/dataset/cache enums, and experiment controls.
- [x] Add fail-before-artifact subprocess tests and table-driven YAML validation for signs, NaN/infinity, enums, and YAML's `off` boolean coercion.
- [x] Make crispness output run-identified by normalized arguments, source Git identity, input identity/digest, and deterministic subset; existing run identity is refused rather than appended.
- [x] Record ImageGen and LlamaGen commits/dirty state plus checkpoint/parquet SHA-256 in pretrained-control output.
- [x] Validate e2e smoke dimensions and config before the CUDA availability gate.

Testing strategy — do not exit the phase until every command passes:
- [x] Focused CLI/config/eval/experiment commands — 52 passed in 30.81s; three review-driven failure-order/provenance regressions passed in 1.71s.
- [x] Same-count/different-dataset and incomplete/no-manifest regressions clear stale FID real images.
- [x] Artifact tests load tiny plus all four Imagewoof YAML configurations successfully.

### [x] Phase 4: Reconcile staged workflow and documentation
Make public guidance match verified behavior and keep experimental boundaries explicit.
- [x] Retain strict encoder/decoder-only reconstruction initialization, fresh quantizer/AR state, and CLI mutual exclusion with resume.
- [x] Correct the staged IBQ command's former FSQ description.
- [x] Define hard/soft metrics as effective-batch aggregates and document content-identified probe/pretrained provenance.
- [x] Label RTX 4090 full-objective results as historical and explicitly not rerun for the stabilized commit.
- [x] Add plan 004 to `plans/README.md` with its dependency/reconciliation role.
- [x] Confirm `.gitignore` excludes generated experiment output; preservation snapshot contains no tracked `artifacts/` or `runs/`.

Testing strategy — do not exit the phase until every command passes:
- [x] Focused warm-start and mutual-exclusion command — 2 passed in 1.70s.
- [x] Documentation search found no stale IBQ/FSQ contradiction or last-microbatch public claim.
- [x] `git diff --check b40e1b9` — passed.

### [x] Phase 5: Simplify, verify, and adversarially review
Prove the consolidated behavior before touching `main`.
- [x] Code-simplifier removed only redundant checks/allocations and repaired local formatting; its focused lifecycle, CLI, evaluation, experiment, and artifact commands passed.
- [x] Silent-failure review found three provenance/failure-order blockers. The init checkpoint is now content-bound, incompatible probe checkpoints leave no run directory, and sample prompt files are read before model artifacts; focused rereview verdict: SHIP.
- [x] Complete offline test, type, lock, config-load, and diff-hygiene gates pass.
- [x] Independent adversarial review found two exact-resume blockers. Persistent workers are now disabled so stochastic worker state replays exactly, and real version-2 checkpoint fingerprints migrate through the historical schema; focused rereview verdict: SHIP.
- [x] Record per-criterion evidence and final reviewer verdict in this plan.
- [x] Record CUDA smoke as NOT RUN locally with exact external commands; this is an explicit external gate, not a failure hidden as success.

Final acceptance evidence:
- Exact lifecycle: nonconstant-LR interrupted/resumed state equality, partial final accumulation, stochastic multi-worker epoch replay, old-schema v2 compatibility, and non-finite paired-optimizer transaction regressions pass in `tests/test_training.py`.
- Effective-batch diagnostics: combined hard counts, combined soft assignments, unequal-microbatch scalar weighting, and zero-FSQ/one-IBQ prepass regressions pass in `tests/test_quantizer_metrics.py` and `tests/test_training.py`.
- Evaluation and provenance: FID manifest mismatch/incomplete-cache, fail-before-artifact CLI/config, content-bound experiment identity, incompatible-probe no-output, and pretrained digest regressions pass.
- Workflow/docs: strict reconstruction-only initialization, fresh quantizer/AR state, resume mutual exclusion, IBQ/FSQ wording, and generated-output exclusions were checked against the staged commands.
- Independent precommit verdict after two bounded fix cycles: SHIP; no remaining HIGH/MED blocker. CUDA/product-quality evidence remains external.

Testing strategy — every local command passes:
- [x] `uv lock --check` — resolved 94 packages; lockfile and manifest agree.
- [x] `uv run --frozen --no-sync pytest -q` with CUDA/HF/Transformers/W&B disabled — 95 passed, one known PyTorch bf16 RMSNorm fusion warning, 68.10s.
- [x] `uv run --frozen --no-sync pyrefly check` — zero type errors.
- [x] Load every `configs/*.yaml` with `imagegen.config.load_config` — all five shipped configurations load.
- [x] `git diff --check b40e1b9` — no whitespace errors.
- [x] `git status --short --branch` — every dirty path is an intended candidate path; Phase 6 commits them before the exact-SHA clean-tree gate.
- [x] CUDA smoke — NOT RUN on this non-CUDA workstation. Required external commands:
  `uv run --frozen python -m imagegen.experiments.e2e_config_smoke --config configs/imagewoof_256_e2e_ibq.yaml --batch-size 4 --full-objective`
  and
  `uv run --frozen python -m imagegen.experiments.e2e_config_smoke --config configs/imagewoof_256_e2e_fsq.yaml --batch-size 4 --full-objective`.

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
