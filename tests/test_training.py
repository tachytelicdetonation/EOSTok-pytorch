"""Focused regressions for training accumulation and checkpoint lifecycle.

Run:  python tests/test_training.py
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset, TensorDataset

from imagegen.config import Config
from imagegen.data.loader import build_loader
from imagegen.models.quantizer import IBQQuantizer
from imagegen.training.checkpoint import (
    TrainingSchedule,
    atomic_torch_save,
    capture_training_metadata,
    criterion_checkpoint_state_dict,
    load_criterion_checkpoint_state,
    load_reconstruction_initialization,
    load_training_metadata,
    restore_data_iterator,
    restore_rng_state,
    start_data_iterator,
)
from imagegen.training.ema import EMA
from imagegen.training.train_loop import (
    apply_optimizer_step,
    resolve_training_schedule,
    validate_training_inputs,
)

class _StochasticDataset(Dataset):
    def __len__(self) -> int:
        return 18

    def __getitem__(self, index: int) -> tuple[int, torch.Tensor]:
        return index, torch.rand(())


def test_reconstruction_initialization_loads_only_encoder_and_decoder() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Linear(3, 4)
            self.decoder = nn.Linear(4, 3)
            self.quantizer = nn.Linear(4, 4)
            self.ar = nn.Linear(4, 5)

    source = Model()
    target = Model()
    quantizer_before = target.quantizer.weight.detach().clone()
    ar_before = target.ar.weight.detach().clone()

    load_reconstruction_initialization(target, source.state_dict())

    assert torch.equal(target.encoder.weight, source.encoder.weight)
    assert torch.equal(target.decoder.weight, source.decoder.weight)
    assert torch.equal(target.quantizer.weight, quantizer_before)
    assert torch.equal(target.ar.weight, ar_before)

    incomplete = {
        key: value
        for key, value in source.state_dict().items()
        if key != "decoder.bias"
    }
    with pytest.raises(RuntimeError, match="missing keys"):
        load_reconstruction_initialization(target, incomplete)


def test_accumulated_entropy_matches_full_effective_batch() -> None:
    """Micro-batches use the full effective-batch assignment distribution.

    Unequal micro-batch sizes make this catch both an unweighted mean and the
    old behavior that computed codebook entropy independently per micro-batch.
    """
    torch.manual_seed(7)
    full_quantizer = IBQQuantizer(codebook_size=7, latent_dim=5, temperature=0.6)
    micro_quantizer = IBQQuantizer(codebook_size=7, latent_dim=5, temperature=0.6)
    micro_quantizer.load_state_dict(full_quantizer.state_dict())

    z_full = torch.randn(5, 3, 5, requires_grad=True)
    z_micro = z_full.detach().clone().requires_grad_(True)

    full_loss = full_quantizer(z_full)["entropy_loss"]
    full_loss.backward()

    micro_batches = [z_micro[:1], z_micro[1:]]
    stats = [micro_quantizer.assignment_statistics(z) for z in micro_batches]
    assignment_sum = sum((item[0] for item in stats), torch.zeros(7))
    token_count = sum(item[1] for item in stats)
    effective_mean = assignment_sum / token_count

    micro_loss = z_micro.new_zeros(())
    for z, (_, count) in zip(micro_batches, stats):
        weight = count / token_count
        micro_loss = micro_loss + weight * micro_quantizer(
            z, batch_assignment_mean=effective_mean
        )["entropy_loss"]
    micro_loss.backward()

    assert torch.allclose(micro_loss, full_loss, atol=1e-6, rtol=1e-5)
    assert z_micro.grad is not None
    assert z_full.grad is not None
    assert torch.allclose(z_micro.grad, z_full.grad, atol=1e-6, rtol=1e-5)
    assert full_quantizer.codebook.grad is not None
    assert micro_quantizer.codebook.grad is not None
    assert torch.allclose(
        micro_quantizer.codebook.grad,
        full_quantizer.codebook.grad,
        atol=1e-6,
        rtol=1e-5,
    )


def test_single_micro_batch_keeps_the_original_entropy_formula() -> None:
    torch.manual_seed(11)
    quantizer = IBQQuantizer(codebook_size=5, latent_dim=4, temperature=0.8)
    z = torch.randn(3, 2, 4)
    result = quantizer(z)

    with torch.no_grad():
        probability_sum, token_count = quantizer.assignment_statistics(z)
        z_normalized = F.normalize(z.float(), dim=-1)
        codebook = F.normalize(quantizer.codebook.float(), dim=-1)
        probabilities = (
            torch.einsum("bld,kd->blk", z_normalized, codebook)
            / quantizer.temperature
        ).softmax(dim=-1)
        flat = probabilities.reshape(-1, quantizer.codebook_size)
        per_token_entropy = -(flat * (flat + 1e-8).log()).sum(-1).mean()
        mean_probability = probability_sum / token_count
        codebook_entropy = -(
            mean_probability * (mean_probability + 1e-8).log()
        ).sum()
        expected = per_token_entropy - codebook_entropy

    assert torch.allclose(result["entropy_loss"], expected, atol=1e-7, rtol=1e-6)


class _PerceptualFixture(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lpips = nn.Linear(3, 3)
        self.calibration = nn.Linear(3, 1, bias=False)
        for parameter in self.lpips.parameters():
            parameter.requires_grad_(False)


class _VFMFixture(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vfm = nn.Linear(3, 3)
        self.proj_enc = nn.Linear(3, 2)
        for parameter in self.vfm.parameters():
            parameter.requires_grad_(False)


class _CriterionFixture(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.perceptual = _PerceptualFixture()
        self.vfm = _VFMFixture()


def test_criterion_checkpoint_omits_only_reproducible_frozen_backbones() -> None:
    criterion = _CriterionFixture()
    full_state = criterion.state_dict()
    lean_state = criterion_checkpoint_state_dict(criterion)

    assert not any(key.startswith("perceptual.lpips.") for key in lean_state)
    assert not any(key.startswith("vfm.vfm.") for key in lean_state)
    assert "perceptual.calibration.weight" in lean_state
    assert "vfm.proj_enc.weight" in lean_state

    restored_lean = _CriterionFixture()
    load_criterion_checkpoint_state(restored_lean, lean_state)
    assert torch.equal(
        restored_lean.perceptual.calibration.weight,
        criterion.perceptual.calibration.weight,
    )

    # Full legacy criterion states remain accepted during migration.
    restored_full = _CriterionFixture()
    load_criterion_checkpoint_state(restored_full, full_state)
    assert torch.equal(
        restored_full.vfm.proj_enc.weight, criterion.vfm.proj_enc.weight
    )

    bad_state = dict(lean_state)
    bad_state.pop("vfm.proj_enc.weight")
    try:
        load_criterion_checkpoint_state(_CriterionFixture(), bad_state)
    except RuntimeError as exc:
        assert "vfm.proj_enc.weight" in str(exc)
    else:
        raise AssertionError("unrelated missing criterion state must be rejected")


def test_criterion_checkpoint_refuses_to_drop_trainable_backbone_state() -> None:
    criterion = _CriterionFixture()
    criterion.vfm.vfm.weight.requires_grad_(True)
    try:
        criterion_checkpoint_state_dict(criterion)
    except ValueError as exc:
        assert "trainable" in str(exc)
        assert "vfm.vfm.weight" in str(exc)
    else:
        raise AssertionError("trainable backbone state must never be filtered")


def _shuffled_loader(
    generator: torch.Generator, num_workers: int = 0
) -> DataLoader:
    return DataLoader(
        TensorDataset(torch.arange(18)),
        batch_size=3,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )


def _schedule(total_steps: int = 10, grad_accum: int = 1) -> TrainingSchedule:
    return TrainingSchedule(
        total_steps=total_steps,
        total_microbatches=total_steps * grad_accum,
        grad_accum=grad_accum,
    )


def test_checkpoint_after_update_resumes_at_the_next_optimizer_step() -> None:
    cfg = Config()
    generator = torch.Generator().manual_seed(13)
    loader = _shuffled_loader(generator)
    _, epoch_generator_state = start_data_iterator(loader, generator)

    # Optimizer update index 5 has completed, so the checkpoint's step is 6.
    schedule = _schedule()
    payload = capture_training_metadata(
        next_step=6,
        cfg=cfg,
        schedule=schedule,
        loader_generator=generator,
        epoch=0,
        batch_in_epoch=0,
        epoch_generator_state=epoch_generator_state,
    )
    resumed = load_training_metadata(payload, cfg, schedule)

    assert payload["checkpoint_version"] >= 1
    assert payload["step"] == 6
    assert resumed.next_step == 6
    assert resumed.legacy is False
    assert payload["config"]["snapshot"]["seed"] == cfg.seed
    assert payload["config"]["fingerprint"]
    assert payload["schedule"] == {
        "total_steps": 10,
        "total_microbatches": 10,
        "grad_accum": 1,
    }


def test_rng_and_data_cursor_round_trip() -> None:
    cfg = Config()
    random.seed(41)
    torch.manual_seed(43)
    generator = torch.Generator().manual_seed(47)
    loader = _shuffled_loader(generator)
    data_iter, epoch_generator_state = start_data_iterator(loader, generator)
    next(data_iter)
    next(data_iter)

    schedule = _schedule()
    payload = capture_training_metadata(
        next_step=3,
        cfg=cfg,
        schedule=schedule,
        loader_generator=generator,
        epoch=0,
        batch_in_epoch=2,
        epoch_generator_state=epoch_generator_state,
    )
    expected_batch = next(data_iter)[0]
    expected_python = random.random()
    expected_torch = torch.rand(4)
    expected_cuda = torch.rand(4, device="cuda") if torch.cuda.is_available() else None

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "last.ckpt"
        atomic_torch_save(payload, path)
        assert path.is_file()
        assert not list(path.parent.glob(f".{path.name}.*.tmp"))
        loaded = torch.load(path, map_location="cpu", weights_only=True)

    resumed = load_training_metadata(loaded, cfg, schedule)
    assert resumed.data is not None
    resumed_generator = torch.Generator().manual_seed(999)
    resumed_loader = _shuffled_loader(resumed_generator)
    resumed_iter = restore_data_iterator(
        resumed_loader, resumed_generator, resumed.data
    )
    assert resumed.rng is not None
    restore_rng_state(resumed.rng)

    assert torch.equal(next(resumed_iter)[0], expected_batch)
    assert random.random() == expected_python
    assert torch.equal(torch.rand(4), expected_torch)
    if expected_cuda is not None:
        assert torch.equal(torch.rand(4, device="cuda"), expected_cuda)


def test_multi_worker_cursor_reconstruction_is_deterministic() -> None:
    cfg = Config()
    cfg.data.dataset = "random"
    cfg.data.num_workers = 2
    production_loader = build_loader(cfg.data)
    assert production_loader.persistent_workers is False

    generator = torch.Generator().manual_seed(53)
    loader = DataLoader(
        _StochasticDataset(),
        batch_size=3,
        shuffle=True,
        num_workers=2,
        generator=generator,
    )

    first_epoch, _ = start_data_iterator(loader, generator)
    list(first_epoch)
    data_iter, epoch_generator_state = start_data_iterator(loader, generator)
    next(data_iter)
    next(data_iter)
    schedule = _schedule()
    payload = capture_training_metadata(
        next_step=1,
        cfg=cfg,
        schedule=schedule,
        loader_generator=generator,
        epoch=1,
        batch_in_epoch=2,
        epoch_generator_state=epoch_generator_state,
    )
    expected = list(data_iter)

    resumed = load_training_metadata(payload, cfg, schedule)
    assert resumed.data is not None
    resumed_generator = torch.Generator().manual_seed(101)
    resumed_loader = DataLoader(
        _StochasticDataset(),
        batch_size=3,
        shuffle=True,
        num_workers=2,
        generator=resumed_generator,
    )
    actual = list(
        restore_data_iterator(
            resumed_loader,
            resumed_generator,
            resumed.data,
        )
    )

    assert len(actual) == len(expected)
    for actual_batch, expected_batch in zip(actual, expected):
        assert torch.equal(actual_batch[0], expected_batch[0])
        assert torch.equal(actual_batch[1], expected_batch[1])


def test_legacy_resume_requires_an_explicit_inexact_override() -> None:
    cfg = Config()
    schedule = _schedule()
    with pytest.raises(RuntimeError, match="allow-inexact-resume"):
        load_training_metadata({"step": 9}, cfg, schedule)

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        resumed = load_training_metadata(
            {"step": 9}, cfg, schedule, allow_inexact=True
        )

    assert resumed.next_step == 9
    assert resumed.legacy is True
    assert resumed.data is None
    assert resumed.rng is None
    assert resumed.schedule == schedule
    assert any(
        "Exact schedule continuation is unavailable" in str(item.message)
        for item in seen
    )


def test_version_two_resume_requires_an_explicit_inexact_override() -> None:
    cfg = Config()
    schedule = _schedule()
    generator = torch.Generator().manual_seed(67)
    loader = _shuffled_loader(generator)
    _, epoch_generator_state = start_data_iterator(loader, generator)
    payload = capture_training_metadata(
        next_step=2,
        cfg=cfg,
        schedule=schedule,
        loader_generator=generator,
        epoch=0,
        batch_in_epoch=0,
        epoch_generator_state=epoch_generator_state,
    )
    snapshot = payload["config"]["snapshot"]
    snapshot["quantizer"].pop("kind")
    snapshot["quantizer"].pop("fsq_levels")
    canonical = json.dumps(snapshot, sort_keys=True, separators=(",", ":"))
    payload["config"]["fingerprint"] = hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()
    payload["checkpoint_version"] = 2
    payload.pop("schedule")

    with pytest.raises(RuntimeError, match="allow-inexact-resume"):
        load_training_metadata(payload, cfg, schedule)
    with pytest.warns(RuntimeWarning, match="version 2"):
        resumed = load_training_metadata(
            payload, cfg, schedule, allow_inexact=True
        )
    assert resumed.legacy is True
    assert resumed.data is payload["data"]

    fsq_cfg = Config()
    fsq_cfg.quantizer.kind = "fsq"
    with pytest.raises(RuntimeError, match="fingerprint"):
        load_training_metadata(payload, fsq_cfg, schedule, allow_inexact=True)


def test_schedule_mismatch_is_rejected_before_resume() -> None:
    cfg = Config()
    schedule = _schedule(total_steps=4, grad_accum=2)
    generator = torch.Generator().manual_seed(71)
    loader = _shuffled_loader(generator)
    _, epoch_generator_state = start_data_iterator(loader, generator)
    payload = capture_training_metadata(
        next_step=2,
        cfg=cfg,
        schedule=schedule,
        loader_generator=generator,
        epoch=0,
        batch_in_epoch=0,
        epoch_generator_state=epoch_generator_state,
    )
    with pytest.raises(RuntimeError, match="schedule"):
        load_training_metadata(
            payload,
            cfg,
            _schedule(total_steps=5, grad_accum=2),
        )


def test_training_schedule_carries_partial_accumulation_across_epochs() -> None:
    schedule = resolve_training_schedule(
        loader_batches=5,
        grad_accum=2,
        epochs=1,
        max_steps=None,
    )
    assert schedule.total_steps == 3
    assert schedule.total_microbatches == 5
    assert [
        schedule.microbatches_for_step(step)
        for step in range(schedule.total_steps)
    ] == [2, 2, 1]

    oversized = resolve_training_schedule(
        loader_batches=3,
        grad_accum=4,
        epochs=1,
        max_steps=None,
    )
    assert oversized.total_steps == 1
    assert oversized.microbatches_for_step(0) == 3

    overridden = resolve_training_schedule(
        loader_batches=3,
        grad_accum=4,
        epochs=99,
        max_steps=2,
    )
    assert overridden.total_steps == 2
    assert overridden.total_microbatches == 8


@pytest.mark.parametrize("bad_optimizer", ["generator", "discriminator"])
def test_nonfinite_gradients_cannot_partially_update_optimizer_pair(
    bad_optimizer: str,
) -> None:
    model = nn.Linear(1, 1, bias=False)
    discriminator = nn.Linear(1, 1, bias=False)
    opt_g = torch.optim.Adam(model.parameters(), lr=0.1)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=0.1)
    ema = EMA(model, decay=0.9)
    ema_shadow = cast(nn.Linear, ema.shadow)

    model.weight.grad = torch.ones_like(model.weight)
    discriminator.weight.grad = torch.ones_like(discriminator.weight)
    if bad_optimizer == "generator":
        model.weight.grad.fill_(float("nan"))
    else:
        discriminator.weight.grad.fill_(float("nan"))

    model_before = model.weight.detach().clone()
    discriminator_before = discriminator.weight.detach().clone()
    ema_before = ema_shadow.weight.detach().clone()
    with pytest.raises(FloatingPointError, match=bad_optimizer):
        apply_optimizer_step(
            opt_g=opt_g,
            opt_d=opt_d,
            model=model,
            ema=ema,
            grad_clip=1.0,
            step=3,
            step_discriminator=True,
        )

    assert torch.equal(model.weight, model_before)
    assert torch.equal(discriminator.weight, discriminator_before)
    assert torch.equal(ema_shadow.weight, ema_before)
    assert not opt_g.state
    assert not opt_d.state


def test_training_inputs_reject_empty_loader_and_nonpositive_accumulation() -> None:
    empty_loader = DataLoader(
        TensorDataset(torch.empty(0)), batch_size=2, drop_last=True
    )
    try:
        validate_training_inputs(empty_loader, grad_accum=1)
    except ValueError as exc:
        assert "zero batches" in str(exc)
        assert "drop_last" in str(exc)
    else:
        raise AssertionError("an empty training loader must fail before training")

    nonempty_loader = DataLoader(TensorDataset(torch.arange(2)), batch_size=1)
    for grad_accum in (0, -1):
        try:
            validate_training_inputs(nonempty_loader, grad_accum=grad_accum)
        except ValueError as exc:
            assert "grad_accum" in str(exc)
            assert "> 0" in str(exc)
        else:
            raise AssertionError("non-positive grad_accum must be rejected")


def _write_tiny_training_config(path: Path, out_dir: Path) -> None:
    config = {
        "run_name": "resume-integration",
        "seed": 61,
        "device": "cpu",
        "amp": "off",
        "data": {
            "dataset": "random",
            "image_size": 8,
            "channels": 1,
            "batch_size": 2,
            "num_workers": 0,
        },
        "text": {
            "model_name": "__tiny__",
            "max_length": 4,
            "freeze": True,
            "save_encoder_state": False,
            "cache_dataset": False,
        },
        "tokenizer": {
            "patch_size": 4,
            "hidden_dim": 16,
            "enc_layers": 1,
            "dec_layers": 1,
            "num_heads": 2,
            "num_latent_tokens": 2,
            "latent_dim": 4,
        },
        "quantizer": {
            "codebook_size": 8,
            "temperature": 0.7,
            "commit_weight": 0.001,
            "entropy_weight": 0.01,
        },
        "ar": {
            "layers": 1,
            "hidden_dim": 16,
            "num_heads": 2,
            "condition_dropout": 0.5,
        },
        "vfm": {"enabled": False},
        "loss": {
            "gan": 0.0,
            "lpips_enabled": False,
        },
        "train": {
            "epochs": 10,
            "lr": 0.001,
            "min_lr": 0.0001,
            "ema_decay": 0.9,
            "nested_dropout": 0.5,
            "grad_accum": 2,
            "grad_clip": 1.0,
            "log_every": 100,
            "sample_every": 100,
            "ckpt_every": 100,
            "out_dir": str(out_dir),
        },
    }
    path.write_text(yaml.safe_dump(config, sort_keys=True))


def _run_tiny_training(
    config: Path,
    max_steps: int,
    resume: Path | None = None,
    stop_after: int | None = None,
) -> None:
    root = Path(__file__).resolve().parents[1]
    command = [
        sys.executable,
        "-m",
        "imagegen.cli.train",
        "--config",
        str(config),
        "--max-steps",
        str(max_steps),
        "--text-cache",
        "off",
    ]
    if stop_after is not None:
        command.extend(["--stop-after", str(stop_after)])
    if resume is not None:
        command.extend(["--resume", str(resume)])
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(root)
    subprocess.run(
        command,
        cwd=root,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )


def _assert_nested_state_equal(expected: Any, actual: Any, path: str) -> None:
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or not torch.equal(expected, actual):
            raise AssertionError(f"training state differs at {path}")
        return
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(expected) != set(actual):
            raise AssertionError(f"training state keys differ at {path}")
        for key in expected:
            _assert_nested_state_equal(expected[key], actual[key], f"{path}.{key}")
        return
    if isinstance(expected, (list, tuple)):
        if not isinstance(actual, type(expected)) or len(expected) != len(actual):
            raise AssertionError(f"training state sequence differs at {path}")
        for index, (expected_item, actual_item) in enumerate(zip(expected, actual)):
            _assert_nested_state_equal(
                expected_item, actual_item, f"{path}[{index}]"
            )
        return
    if expected != actual:
        raise AssertionError(
            f"training state differs at {path}: {expected!r} != {actual!r}"
        )


def test_interrupted_training_matches_uninterrupted_training() -> None:
    """The real trainer resumes without repeating work or restarting RNG/data."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        full_out = root / "full"
        resumed_out = root / "resumed"
        full_config = root / "full.yaml"
        resumed_config = root / "resumed.yaml"
        _write_tiny_training_config(full_config, full_out)
        _write_tiny_training_config(resumed_config, resumed_out)

        _run_tiny_training(full_config, max_steps=4)
        _run_tiny_training(
            resumed_config,
            max_steps=4,
            stop_after=2,
        )
        resume_checkpoint = resumed_out / "last.ckpt"
        _run_tiny_training(
            resumed_config,
            max_steps=4,
            resume=resume_checkpoint,
        )

        full = torch.load(
            full_out / "last.ckpt", map_location="cpu", weights_only=True
        )
        resumed = torch.load(
            resume_checkpoint, map_location="cpu", weights_only=True
        )

    assert full["step"] == 4, "uninterrupted run did not finish four updates"
    assert resumed["step"] == 4, "resume repeated or skipped an optimizer step"
    for key in (
        "model",
        "ema",
        "opt_g",
        "opt_d",
        "criterion",
        "adversary",
        "data",
        "rng",
        "schedule",
    ):
        _assert_nested_state_equal(full[key], resumed[key], key)


if __name__ == "__main__":
    test_accumulated_entropy_matches_full_effective_batch()
    test_single_micro_batch_keeps_the_original_entropy_formula()
    test_criterion_checkpoint_omits_only_reproducible_frozen_backbones()
    test_criterion_checkpoint_refuses_to_drop_trainable_backbone_state()
    test_checkpoint_after_update_resumes_at_the_next_optimizer_step()
    test_rng_and_data_cursor_round_trip()
    test_multi_worker_cursor_reconstruction_is_deterministic()
    test_legacy_resume_requires_an_explicit_inexact_override()
    test_version_two_resume_requires_an_explicit_inexact_override()
    test_schedule_mismatch_is_rejected_before_resume()
    test_training_schedule_carries_partial_accumulation_across_epochs()
    test_training_inputs_reject_empty_loader_and_nonpositive_accumulation()
    test_interrupted_training_matches_uninterrupted_training()
    print("training lifecycle tests passed")
