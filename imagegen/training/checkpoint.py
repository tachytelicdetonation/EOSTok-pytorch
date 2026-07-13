"""Checkpoint helpers for caption-conditioned ImageGen models."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, RandomSampler

from ..config import Config


TEXT_ENCODER_PREFIX = "ar.text.encoder."
RECONSTRUCTION_PREFIXES = ("encoder.", "decoder.")
FROZEN_CRITERION_PREFIXES = ("perceptual.lpips.", "vfm.vfm.")
CHECKPOINT_VERSION = 3


@dataclass(frozen=True)
class TrainingSchedule:
    """Immutable optimizer horizon and its micro-batch budget."""

    total_steps: int
    total_microbatches: int
    grad_accum: int

    def __post_init__(self) -> None:
        if self.total_steps <= 0:
            raise ValueError("Training schedule total_steps must be positive")
        if self.total_microbatches <= 0:
            raise ValueError("Training schedule total_microbatches must be positive")
        if self.grad_accum <= 0:
            raise ValueError("Training schedule grad_accum must be positive")
        if self.total_steps != math.ceil(self.total_microbatches / self.grad_accum):
            raise ValueError(
                "Training schedule total_steps must equal "
                "ceil(total_microbatches / grad_accum)"
            )

    def microbatches_for_step(self, step: int) -> int:
        if not 0 <= step < self.total_steps:
            raise ValueError(
                f"Training step {step} is outside schedule [0, {self.total_steps})"
            )
        remaining = self.total_microbatches - step * self.grad_accum
        return min(self.grad_accum, remaining)


@dataclass(frozen=True)
class ResumeMetadata:
    """Lifecycle state restored before the next optimizer update."""

    next_step: int
    legacy: bool
    rng: dict[str, Any] | None
    data: dict[str, Any] | None
    schedule: TrainingSchedule


def omits_text_encoder(cfg: Config) -> bool:
    return cfg.text.freeze and not cfg.text.save_encoder_state


def _require_savable(cfg: Config):
    """A trainable text encoder must be saved; otherwise its weights would be
    lost on save and missing on load. One invariant for both directions."""
    if not cfg.text.freeze and not cfg.text.save_encoder_state:
        raise ValueError(
            "cfg.text.save_encoder_state must be true when cfg.text.freeze is false; "
            "otherwise trainable text-encoder weights would be lost."
        )


def checkpoint_state_dict(module: nn.Module, cfg: Config) -> dict:
    """State dict for checkpoints.

    The text encoder is loaded from its pretrained source at construction time.
    By default we save only the trainable caption-conditioning projections and
    AR/image modules so checkpoints do not duplicate a frozen LLM/VLM backbone.
    """
    _require_savable(cfg)
    state = module.state_dict()
    if not omits_text_encoder(cfg):
        return state
    return {k: v for k, v in state.items() if not k.startswith(TEXT_ENCODER_PREFIX)}


def load_checkpoint_state(module: nn.Module, state: dict, cfg: Config):
    """Load a model/EMA state, allowing omitted frozen text-encoder weights."""
    _require_savable(cfg)
    if not omits_text_encoder(cfg):
        module.load_state_dict(state)
        return

    result = module.load_state_dict(state, strict=False)
    missing = set(result.missing_keys)
    unexpected = set(result.unexpected_keys)
    allowed_missing = {
        key for key in module.state_dict()
        if key.startswith(TEXT_ENCODER_PREFIX)
    }
    bad_missing = sorted(missing - allowed_missing)
    if bad_missing or unexpected:
        parts = []
        if bad_missing:
            parts.append(f"missing keys: {bad_missing[:8]}")
        if unexpected:
            parts.append(f"unexpected keys: {sorted(unexpected)[:8]}")
        raise RuntimeError("Invalid checkpoint state (" + "; ".join(parts) + ")")


def load_reconstruction_initialization(module: nn.Module, state: dict) -> None:
    """Initialize exactly the trainable encoder/decoder from a probe checkpoint.

    Quantizer and AR parameters deliberately remain freshly initialized so the
    subsequent run can introduce discrete codes and optimize the complete model
    end to end.  Exact key matching prevents a partial warm start from looking
    successful after an architecture change.
    """
    expected = {
        key
        for key in module.state_dict()
        if key.startswith(RECONSTRUCTION_PREFIXES)
    }
    reconstruction_state = {
        key: value
        for key, value in state.items()
        if key.startswith(RECONSTRUCTION_PREFIXES)
    }
    provided = set(reconstruction_state)
    missing_reconstruction = sorted(expected - provided)
    extra_reconstruction = sorted(provided - expected)
    if missing_reconstruction or extra_reconstruction:
        parts = []
        if missing_reconstruction:
            parts.append(f"missing keys: {missing_reconstruction[:8]}")
        if extra_reconstruction:
            parts.append(f"unexpected keys: {extra_reconstruction[:8]}")
        raise RuntimeError(
            "Invalid reconstruction initialization (" + "; ".join(parts) + ")"
        )
    module.load_state_dict(reconstruction_state, strict=False)


def _filtered_criterion_keys(module: nn.Module) -> set[str]:
    trainable = sorted(
        name
        for name, parameter in module.named_parameters()
        if parameter.requires_grad
        and name.startswith(FROZEN_CRITERION_PREFIXES)
    )
    if trainable:
        raise ValueError(
            "Criterion checkpoint filtering would drop trainable backbone state: "
            f"{trainable[:8]}"
        )
    return {
        key
        for key in module.state_dict()
        if key.startswith(FROZEN_CRITERION_PREFIXES)
    }


def criterion_checkpoint_state_dict(module: nn.Module) -> dict:
    """Save criterion state without reproducible frozen LPIPS/VFM backbones."""
    omitted = _filtered_criterion_keys(module)
    return {
        key: value
        for key, value in module.state_dict().items()
        if key not in omitted
    }


def load_criterion_checkpoint_state(module: nn.Module, state: dict) -> None:
    """Load lean criterion state or a legacy state containing full backbones."""
    current = module.state_dict()
    if set(state) == set(current):
        module.load_state_dict(state)
        return

    allowed_missing = _filtered_criterion_keys(module)
    result = module.load_state_dict(state, strict=False)
    bad_missing = sorted(set(result.missing_keys) - allowed_missing)
    unexpected = sorted(result.unexpected_keys)
    if bad_missing or unexpected:
        parts = []
        if bad_missing:
            parts.append(f"missing keys: {bad_missing[:8]}")
        if unexpected:
            parts.append(f"unexpected keys: {unexpected[:8]}")
        raise RuntimeError(
            "Invalid criterion checkpoint state (" + "; ".join(parts) + ")"
        )


def _config_identity(
    cfg: Config,
    checkpoint_version: int = CHECKPOINT_VERSION,
) -> dict[str, Any]:
    snapshot = asdict(cfg)
    if checkpoint_version == 2:
        snapshot["quantizer"].pop("kind")
        snapshot["quantizer"].pop("fsq_levels")
    canonical = json.dumps(snapshot, sort_keys=True, separators=(",", ":"))
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {"snapshot": snapshot, "fingerprint": fingerprint}


def capture_rng_state() -> dict[str, Any]:
    """Capture stochastic state that affects training and augmentation."""
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    cuda_states = state.get("cuda", [])
    if cuda_states:
        if not torch.cuda.is_available():
            warnings.warn(
                "Checkpoint contains CUDA RNG state but CUDA is unavailable; "
                "CPU state was restored.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            torch.cuda.set_rng_state_all(cuda_states)


def _bind_loader_generator(loader: DataLoader, generator: torch.Generator) -> None:
    # DataLoader uses this for worker base seeds; RandomSampler uses its own
    # reference. Binding both makes the shuffle/worker stream dedicated and
    # checkpointable without changing dataset semantics.
    loader.generator = generator
    sampler = loader.sampler
    if not isinstance(sampler, RandomSampler):
        raise TypeError("Training loader must use RandomSampler for exact resume")
    sampler.generator = generator


def start_data_iterator(
    loader: DataLoader, generator: torch.Generator
) -> tuple[Iterator, torch.Tensor]:
    """Start an epoch and return its pre-iterator generator state."""
    _bind_loader_generator(loader, generator)
    epoch_generator_state = generator.get_state().clone()
    return iter(loader), epoch_generator_state


def restore_data_iterator(
    loader: DataLoader,
    generator: torch.Generator,
    state: dict[str, Any],
) -> Iterator:
    """Rebuild an epoch iterator and fast-forward to its saved batch cursor."""
    epoch = int(state["epoch"])
    batch_in_epoch = int(state["batch_in_epoch"])
    if epoch < 0 or batch_in_epoch < 0:
        raise ValueError("Data cursor epoch and batch_in_epoch must be non-negative")

    generator.set_state(state["epoch_generator_state"].cpu())
    data_iter, _ = start_data_iterator(loader, generator)
    try:
        for _ in range(batch_in_epoch):
            next(data_iter)
    except StopIteration as exc:
        raise ValueError(
            f"Saved data cursor {batch_in_epoch} exceeds epoch {epoch} length"
        ) from exc

    # Iterator reconstruction should consume the same sampler stream. Restore
    # the recorded current state explicitly so the next epoch is exact too.
    generator.set_state(state["loader_generator_state"].cpu())
    return data_iter


def capture_training_metadata(
    *,
    next_step: int,
    cfg: Config,
    schedule: TrainingSchedule,
    loader_generator: torch.Generator,
    epoch: int,
    batch_in_epoch: int,
    epoch_generator_state: torch.Tensor,
) -> dict[str, Any]:
    """Build versioned metadata where ``step`` is the next optimizer step."""
    if next_step < 0 or next_step > schedule.total_steps:
        raise ValueError("Training step must be within the schedule horizon")
    if epoch < 0 or batch_in_epoch < 0:
        raise ValueError("Training data cursor must be non-negative")
    return {
        "checkpoint_version": CHECKPOINT_VERSION,
        "step": next_step,
        "config": _config_identity(cfg),
        "schedule": asdict(schedule),
        "rng": capture_rng_state(),
        "data": {
            "epoch": epoch,
            "batch_in_epoch": batch_in_epoch,
            "epoch_generator_state": epoch_generator_state.clone(),
            "loader_generator_state": loader_generator.get_state().clone(),
        },
    }


def _validate_config_identity(
    payload: dict[str, Any],
    cfg: Config,
    checkpoint_version: int = CHECKPOINT_VERSION,
) -> None:
    saved_config = payload.get("config")
    expected = _config_identity(cfg, checkpoint_version)
    if (
        (checkpoint_version == 2 and cfg.quantizer.kind != "ibq")
        or not isinstance(saved_config, dict)
        or saved_config.get("fingerprint") != expected["fingerprint"]
    ):
        raise RuntimeError(
            "Checkpoint configuration fingerprint does not match the current config"
        )


def _inexact_resume(
    payload: dict[str, Any],
    schedule: TrainingSchedule,
    reason: str,
) -> ResumeMetadata:
    warnings.warn(
        f"{reason} Exact schedule continuation is unavailable; using the current "
        "resolved schedule because --allow-inexact-resume was supplied.",
        RuntimeWarning,
        stacklevel=3,
    )
    return ResumeMetadata(
        next_step=int(payload["step"]),
        legacy=True,
        rng=payload.get("rng"),
        data=payload.get("data"),
        schedule=schedule,
    )


def load_training_metadata(
    payload: dict[str, Any],
    cfg: Config,
    expected_schedule: TrainingSchedule,
    *,
    allow_inexact: bool = False,
) -> ResumeMetadata:
    """Validate an exact schedule or explicitly opt into legacy continuation."""
    if "step" not in payload:
        raise RuntimeError("Checkpoint is missing its step")

    version = payload.get("checkpoint_version")
    if version is None:
        if not allow_inexact:
            raise RuntimeError(
                "Legacy checkpoint has no schedule metadata; pass "
                "--allow-inexact-resume to continue without exact schedule semantics"
            )
        return _inexact_resume(
            payload,
            expected_schedule,
            "Legacy checkpoint has ambiguous step and data-cursor semantics.",
        )

    parsed_version = int(version)
    if parsed_version == 2:
        _validate_config_identity(payload, cfg, checkpoint_version=2)
        if not allow_inexact:
            raise RuntimeError(
                "Checkpoint version 2 has no schedule metadata; pass "
                "--allow-inexact-resume to continue without exact schedule semantics"
            )
        return _inexact_resume(
            payload,
            expected_schedule,
            "Checkpoint version 2 predates persisted schedule metadata.",
        )
    if parsed_version != CHECKPOINT_VERSION:
        raise RuntimeError(
            f"Unsupported checkpoint version {parsed_version}; "
            f"expected {CHECKPOINT_VERSION}"
        )

    _validate_config_identity(payload, cfg)
    saved_schedule = payload.get("schedule")
    if not isinstance(saved_schedule, dict):
        raise RuntimeError("Checkpoint is missing valid schedule metadata")
    try:
        schedule = TrainingSchedule(**saved_schedule)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Checkpoint has invalid schedule metadata") from exc
    if schedule != expected_schedule:
        raise RuntimeError(
            "Checkpoint schedule does not match the requested training horizon"
        )

    next_step = int(payload["step"])
    if not 0 <= next_step <= schedule.total_steps:
        raise RuntimeError("Checkpoint step is outside its training schedule")
    return ResumeMetadata(
        next_step=next_step,
        legacy=False,
        rng=payload["rng"],
        data=payload["data"],
        schedule=schedule,
    )


def atomic_torch_save(payload: Any, path: str | Path) -> None:
    """Write a checkpoint to a sibling temp file and atomically replace it."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
        torch.save(payload, temp_path)
        os.replace(temp_path, destination)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
