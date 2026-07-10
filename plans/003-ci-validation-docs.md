# Plan 003: Establish complete CI, validation, and operational docs

> **Executor instructions**: Work only in the isolated worktree. Verify action
> commit SHAs from official GitHub repositories before pinning them. Do not change
> remote repository settings or update `plans/README.md`.
>
> **Drift check**: `git diff --stat 4e3b5c6..HEAD -- .github pyproject.toml uv.lock imagegen/cli tests README.md CONTEXT.md docs configs`

## Status

- **Priority**: P1
- **Effort**: M
- **Risk**: LOW
- **Depends on**: none
- **Category**: tests, dx, docs, security
- **Planned at**: `4e3b5c6`, 2026-07-09

## Why this matters

The only CI command executes a manually curated subset of one test file. It omits
the bf16 regression, multimodal tests, type checking, and all new lifecycle tests.
CLI numeric inputs can also hang or fail late. Domain/config documentation still
describes retired behavior, while the public repository has no Dependabot config
or code-scanning workflow.

## Current state

- `.github/workflows/smoke.yml:16-17` runs `uv sync` and then
  `uv run python tests/test_smoke.py` only.
- `tests/test_smoke.py:412-427` manually lists tests and omits the bf16 test.
- `tests/test_multimodal.py` is a separate runnable file not invoked by CI.
- `cli/sample.py:85-99` can make no progress when `--batch-size <= 0`.
- `CONTEXT.md:33-41` describes a borrowed adversary reference that no longer
  exists; the criterion now receives an already computed generator term.
- `configs/imagewoof_256.yaml:1-14` says VFM/GAN/LPIPS are off although enabled.

## Commands

| Purpose | Command | Expected |
|---|---|---|
| Tests | `PYTHONPATH=$PWD /Users/tanmaydeshmukh/Documents/ImageGen/.venv/bin/python -m pytest -q` | all pass |
| Smoke scripts | `PYTHONPATH=$PWD /Users/tanmaydeshmukh/Documents/ImageGen/.venv/bin/python tests/test_smoke.py && PYTHONPATH=$PWD /Users/tanmaydeshmukh/Documents/ImageGen/.venv/bin/python tests/test_multimodal.py` | both pass |
| Typecheck | `/Users/tanmaydeshmukh/Documents/ImageGen/.venv/bin/pyrefly check` | 0 errors |
| Lock | `uv lock --check` | exit 0 |
| Hygiene | `git diff --check` | exit 0 |

## Scope

**In scope**:
- `.github/workflows/smoke.yml`
- `.github/workflows/codeql.yml` (create)
- `.github/dependabot.yml` (create)
- `pyproject.toml`
- `uv.lock`
- `imagegen/cli/sample.py`
- `imagegen/cli/eval.py`
- `tests/test_cli.py` (create)
- `tests/test_smoke.py`
- `tests/test_multimodal.py`
- `README.md`
- `CONTEXT.md`
- `docs/architecture.md`
- `configs/imagewoof_256.yaml` comments only

**Out of scope**:
- Model, objective, training-loop, cache, conditioner, and VFM implementation.
- Remote repository rename, branch protection, or settings API calls.

## Git workflow

- Branch: `codex/audit-ci-docs`
- One commit: `Strengthen CI validation and project guidance`
- Do not push or merge.

## Steps

### 1. Make pytest the complete test runner

Add pytest to the dev dependency group and refresh `uv.lock` with the existing uv
version. Remove reliance on manually curated `__main__` lists for CI; keeping the
script entrypoints for local convenience is acceptable. Add focused CLI tests
for zero/negative counts, batch size, temperature/top-k/top-p bounds, and eval
sample count. Validation should fail fast through `argparse` with actionable text.

**Verify**: `python -m pytest -q` collects smoke, bf16, multimodal, and CLI tests.

### 2. Expand and pin CI

Run lock verification, pytest, and Pyrefly in CI. Resolve the current release-tag
commit SHAs for `actions/checkout`, `astral-sh/setup-uv`, `actions/setup-python`,
and CodeQL from their official repositories; pin full SHAs with release comments.
Add a minimal CodeQL workflow for Python and a weekly Dependabot config for pip
and GitHub Actions. Do not change remote settings.

**Verify**: YAML parses, action refs are 40-character SHAs, and local CI commands pass.

### 3. Correct docs and experiment comments

Update `CONTEXT.md` to describe the actual sibling-adversary boundary. Correct
the 256px header/comments so enabled VFM/LPIPS/GAN and gradient accumulation are
unambiguous. Document the complete verification command and distinguish the
stable image-only model from the Stage-1 unified-stream prototype. Do not claim
the public repository has been renamed or protected.

**Verify**: searches for `borrowed reference` and the false `all OFF` baseline
wording return no stale descriptions.

## Done criteria

- [ ] Pytest collects every test module and all tests pass.
- [ ] CI runs lock check, pytest, and Pyrefly with full action SHA pins.
- [ ] CodeQL and Dependabot configuration files exist and parse.
- [ ] Invalid CLI numeric inputs fail immediately with useful errors.
- [ ] Domain and 256px experiment docs match live code/config.
- [ ] No out-of-scope files changed.

## STOP conditions

- An action SHA cannot be verified from its official repository.
- Adding pytest requires unrelated dependency upgrades.
- CLI validation requires changing public model APIs.
- A documentation claim cannot be verified from current code/config.

## Maintenance notes

New tests should be ordinary pytest-discoverable functions; direct script lists
must never be the source of truth. Repository settings and rename remain an
explicit operator action after the code branch is approved.
