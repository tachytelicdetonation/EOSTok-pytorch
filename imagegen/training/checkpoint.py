"""Checkpoint helpers for caption-conditioned ImageGen models."""

from __future__ import annotations

import hashlib
import json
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
FROZEN_CRITERION_PREFIXES = ("perceptual.lpips.", "vfm.vfm.")
CHECKPOINT_VERSION = 2


@dataclass(frozen=True)
class ResumeMetadata:
    """Lifecycle state restored before the next optimizer update."""

    next_step: int
    legacy: bool
    rng: dict[str, Any] | None
    data: dict[str, Any] | None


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


def _config_identity(cfg: Config) -> dict[str, Any]:
    snapshot = asdict(cfg)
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
    loader_generator: torch.Generator,
    epoch: int,
    batch_in_epoch: int,
    epoch_generator_state: torch.Tensor,
) -> dict[str, Any]:
    """Build versioned metadata where ``step`` is the next optimizer step."""
    if next_step < 0 or epoch < 0 or batch_in_epoch < 0:
        raise ValueError("Training step and data cursor must be non-negative")
    return {
        "checkpoint_version": CHECKPOINT_VERSION,
        "step": next_step,
        "config": _config_identity(cfg),
        "rng": capture_rng_state(),
        "data": {
            "epoch": epoch,
            "batch_in_epoch": batch_in_epoch,
            "epoch_generator_state": epoch_generator_state.clone(),
            "loader_generator_state": loader_generator.get_state().clone(),
        },
    }


def load_training_metadata(payload: dict[str, Any], cfg: Config) -> ResumeMetadata:
    """Validate current metadata, or load legacy ``step`` verbatim.

    Legacy periodic and final checkpoints used different save timing. There is
    no reliable way to infer which kind a file is, so the stored step is used
    explicitly as the next step and exact RNG/data continuation is unavailable.
    """
    if "checkpoint_version" not in payload:
        if "step" not in payload:
            raise RuntimeError("Legacy checkpoint is missing its step")
        warnings.warn(
            "Legacy checkpoint has ambiguous periodic/final step semantics; "
            "using its stored step verbatim as the next optimizer step. Exact "
            "RNG and data-cursor continuation is unavailable.",
            RuntimeWarning,
            stacklevel=2,
        )
        return ResumeMetadata(
            next_step=int(payload["step"]), legacy=True, rng=None, data=None
        )

    version = int(payload["checkpoint_version"])
    if version != CHECKPOINT_VERSION:
        raise RuntimeError(
            f"Unsupported checkpoint version {version}; expected {CHECKPOINT_VERSION}"
        )
    expected = _config_identity(cfg)
    saved_config = payload.get("config")
    if (
        not isinstance(saved_config, dict)
        or saved_config.get("fingerprint") != expected["fingerprint"]
    ):
        raise RuntimeError(
            "Checkpoint configuration fingerprint does not match the current config"
        )
    return ResumeMetadata(
        next_step=int(payload["step"]),
        legacy=False,
        rng=payload["rng"],
        data=payload["data"],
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
