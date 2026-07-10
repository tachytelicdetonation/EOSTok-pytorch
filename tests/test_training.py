"""Focused regressions for training accumulation and checkpoint lifecycle.

Run:  python tests/test_training.py
"""

from __future__ import annotations

import random
import tempfile
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from imagegen.config import Config
from imagegen.models.quantizer import IBQQuantizer
from imagegen.training.checkpoint import (
    atomic_torch_save,
    capture_training_metadata,
    criterion_checkpoint_state_dict,
    load_criterion_checkpoint_state,
    load_training_metadata,
    restore_data_iterator,
    restore_rng_state,
    start_data_iterator,
)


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


def test_checkpoint_after_update_resumes_at_the_next_optimizer_step() -> None:
    cfg = Config()
    generator = torch.Generator().manual_seed(13)
    loader = _shuffled_loader(generator)
    _, epoch_generator_state = start_data_iterator(loader, generator)

    # Optimizer update index 5 has completed, so the checkpoint's step is 6.
    payload = capture_training_metadata(
        next_step=6,
        cfg=cfg,
        loader_generator=generator,
        epoch=0,
        batch_in_epoch=0,
        epoch_generator_state=epoch_generator_state,
    )
    resumed = load_training_metadata(payload, cfg)

    assert payload["checkpoint_version"] >= 1
    assert payload["step"] == 6
    assert resumed.next_step == 6
    assert resumed.legacy is False
    assert payload["config"]["snapshot"]["seed"] == cfg.seed
    assert payload["config"]["fingerprint"]


def test_rng_and_data_cursor_round_trip() -> None:
    cfg = Config()
    random.seed(41)
    torch.manual_seed(43)
    generator = torch.Generator().manual_seed(47)
    loader = _shuffled_loader(generator)
    data_iter, epoch_generator_state = start_data_iterator(loader, generator)
    next(data_iter)
    next(data_iter)

    payload = capture_training_metadata(
        next_step=3,
        cfg=cfg,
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

    resumed = load_training_metadata(loaded, cfg)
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
    generator = torch.Generator().manual_seed(53)
    loader = _shuffled_loader(generator, num_workers=2)
    data_iter, epoch_generator_state = start_data_iterator(loader, generator)
    next(data_iter)
    next(data_iter)
    payload = capture_training_metadata(
        next_step=1,
        cfg=cfg,
        loader_generator=generator,
        epoch=0,
        batch_in_epoch=2,
        epoch_generator_state=epoch_generator_state,
    )
    expected = next(data_iter)[0]

    resumed = load_training_metadata(payload, cfg)
    assert resumed.data is not None
    for seed in (101, 103):
        resumed_generator = torch.Generator().manual_seed(seed)
        resumed_iter = restore_data_iterator(
            _shuffled_loader(resumed_generator, num_workers=2),
            resumed_generator,
            resumed.data,
        )
        assert torch.equal(next(resumed_iter)[0], expected)


def test_legacy_step_loads_without_guessing_old_save_timing() -> None:
    cfg = Config()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        resumed = load_training_metadata({"step": 9}, cfg)

    assert resumed.next_step == 9
    assert resumed.legacy is True
    assert resumed.data is None
    assert resumed.rng is None
    assert any("ambiguous" in str(item.message) for item in seen)


if __name__ == "__main__":
    test_accumulated_entropy_matches_full_effective_batch()
    test_single_micro_batch_keeps_the_original_entropy_formula()
    test_criterion_checkpoint_omits_only_reproducible_frozen_backbones()
    test_criterion_checkpoint_refuses_to_drop_trainable_backbone_state()
    test_checkpoint_after_update_resumes_at_the_next_optimizer_step()
    test_rng_and_data_cursor_round_trip()
    test_multi_worker_cursor_reconstruction_is_deterministic()
    test_legacy_step_loads_without_guessing_old_save_timing()
    print("training lifecycle tests passed")
