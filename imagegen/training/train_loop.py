"""Single-stage ImageGen training loop.

  L = L_VQVAE + lambda_NTP * L_NTP + lambda_APR * L_APR
      + lambda_sem * (L_implicit + L_decoder_align)

with L_VQVAE = L2 + LPIPS + lambda_GAN * L_GAN + lambda_reg * L_reg.

Usage:
  python -m imagegen.cli.train --config configs/imagewoof_64.yaml [--max-steps N]
"""

from __future__ import annotations

import argparse
import contextlib
import math
import random
import time
from pathlib import Path
from typing import cast

import torch
from torchvision.utils import save_image

from ..config import Config, load_config
from ..data import build_loader
from ..models import ImageGen
from ..objectives import Adversary, ImageGenCriterion
from ..text import EncodedText, ensure_caption_cache
from .checkpoint import (
    atomic_torch_save,
    capture_training_metadata,
    checkpoint_state_dict,
    criterion_checkpoint_state_dict,
    load_checkpoint_state,
    load_criterion_checkpoint_state,
    load_training_metadata,
    restore_data_iterator,
    restore_rng_state,
    start_data_iterator,
)
from .ema import EMA


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_dtype(mode: str, device: torch.device):
    if mode == "off":
        return None
    if mode == "bf16":
        return torch.bfloat16
    return torch.bfloat16 if device.type == "cuda" else None  # auto


def cosine_lr(
    step: int, total: int, base: float, minimum: float, warmup: int = 0
) -> float:
    if warmup > 0 and step < warmup:
        return base * (step + 1) / warmup  # linear warmup 0 -> base
    t = min((step - warmup) / max(total - warmup, 1), 1.0)
    return minimum + 0.5 * (base - minimum) * (1 + math.cos(math.pi * t))


def sample_keep_tokens(L: int, p: float) -> int:
    """Nested dropout: with probability p, truncate decoder latents to a
    uniform k in [1, L]; otherwise keep all L."""
    if random.random() < p:
        return random.randint(1, L)
    return L


def prepare_text_caches(cfg: Config, args, device: torch.device):
    """Build (or load) the frozen text-encoder caption caches when requested.
    Returns (train_cache, val_cache, encoder_dim); all None when caching is off."""
    cache_requested = args.text_cache == "on" or (
        args.text_cache == "auto" and cfg.text.freeze and cfg.text.cache_dataset
    )
    if cache_requested and not cfg.text.freeze:
        raise ValueError(
            "Text cache requires cfg.text.freeze=true; trainable encoders must stay live."
        )
    if not cache_requested:
        return None, None, None

    print("[imagegen] preparing frozen text-encoder caption caches")
    train_cache = ensure_caption_cache(
        cfg, train=True, device=device, rebuild=args.rebuild_text_cache
    )
    val_cache = ensure_caption_cache(
        cfg, train=False, device=device, rebuild=args.rebuild_text_cache
    )
    if train_cache.encoder_dim != val_cache.encoder_dim:
        raise ValueError(
            "Train/validation text caches have different encoder dimensions."
        )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(
        f"[imagegen] text cache ready: train={len(train_cache)} "
        f"val={len(val_cache)} dim={train_cache.encoder_dim}"
    )
    return train_cache, val_cache, train_cache.encoder_dim


def build_optimizers(model, criterion, adversary, tc):
    """Generator + discriminator optimizers. Adam with different beta2 for the
    tokenizer vs AR groups (Table 9); the criterion's trainable params (VFM
    projectors; PerceptualLoss is frozen) ride in the tokenizer group. The
    discriminator is the only thing the adversary owns params for."""
    tok_params = (
        list(model.encoder.parameters())
        + list(model.decoder.parameters())
        + list(model.quantizer.parameters())
        + [p for p in criterion.parameters() if p.requires_grad]
    )
    ar_params = [p for p in model.ar.parameters() if p.requires_grad]
    opt_g = torch.optim.Adam(
        [
            {"params": tok_params, "betas": (tc.beta1, tc.beta2_tokenizer)},
            {"params": ar_params, "betas": (tc.beta1, tc.beta2_ar)},
        ],
        lr=tc.lr,
    )
    opt_d = torch.optim.Adam(
        adversary.parameters(), lr=tc.disc_lr, betas=(tc.beta1, tc.beta2_tokenizer)
    )
    return opt_g, opt_d


def validate_training_inputs(loader, grad_accum: int) -> int:
    """Reject lifecycle inputs that cannot produce an optimizer update."""
    if grad_accum <= 0:
        raise ValueError(f"train.grad_accum must be > 0, got {grad_accum}")
    if len(loader) == 0:
        raise ValueError(
            "Training loader produced zero batches; the dataset may be smaller "
            "than data.batch_size while drop_last=True."
        )
    return grad_accum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Stop early (overrides epochs); useful for smoke tests",
    )
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument(
        "--text-cache",
        choices=["auto", "on", "off"],
        default="auto",
        help="Precompute frozen text-encoder caption features for dataset splits",
    )
    ap.add_argument(
        "--rebuild-text-cache",
        action="store_true",
        help="Rebuild cached caption features even if a matching cache exists",
    )
    args = ap.parse_args()

    cfg: Config = load_config(args.config)
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)

    device = pick_device(cfg.device)
    if device.type == "cuda":  # free ~1.3-2x matmul throughput, no accuracy cost here
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dtype = amp_dtype(cfg.amp, device)
    out_dir = Path(cfg.train.out_dir)
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    print(f"[imagegen] device={device} amp={dtype} out={out_dir}")

    train_text_cache, val_text_cache, text_encoder_dim = prepare_text_caches(
        cfg, args, device
    )

    loader_generator = torch.Generator().manual_seed(cfg.seed)
    loader = build_loader(cfg.data, train=True, text_cache=train_text_cache)
    # An optimizer step consumes `accum` micro-batches; `step` (and thus
    # total_steps, warmup, lr schedule, logging) counts OPTIMIZER steps.
    accum = validate_training_inputs(loader, cfg.train.grad_accum)
    opt_steps_per_epoch = max(1, len(loader) // accum)
    total_steps = args.max_steps or cfg.train.epochs * opt_steps_per_epoch
    warmup_steps = int(cfg.train.warmup_ratio * total_steps)

    model = ImageGen(
        cfg,
        load_text_encoder=train_text_cache is None,
        text_encoder_dim=text_encoder_dim,
    ).to(device)
    # The objective, as two sibling modules (opposed optimizers).
    adversary = Adversary(cfg).to(device)
    criterion = ImageGenCriterion(cfg).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[imagegen] model params: {n_params / 1e6:.1f}M "
        f"(tokenizer {sum(p.numel() for m in (model.encoder, model.decoder, model.quantizer) for p in m.parameters()) / 1e6:.1f}M, "
        f"AR {sum(p.numel() for p in model.ar.parameters()) / 1e6:.1f}M)"
    )

    tc = cfg.train
    opt_g, opt_d = build_optimizers(model, criterion, adversary, tc)

    ema_shadow = None
    if train_text_cache is not None:
        ema_shadow = ImageGen(
            cfg,
            load_text_encoder=False,
            text_encoder_dim=text_encoder_dim,
        ).to(device)
        load_checkpoint_state(ema_shadow, checkpoint_state_dict(model, cfg), cfg)
    ema = EMA(model, tc.ema_decay, shadow=ema_shadow)

    step = 0
    epoch = 0
    batch_in_epoch = 0
    epoch_generator_state = loader_generator.get_state().clone()

    def checkpoint() -> dict:
        payload = {
            "model": checkpoint_state_dict(model, cfg),
            "adversary": adversary.state_dict(),
            "criterion": criterion_checkpoint_state_dict(criterion),
            "ema": checkpoint_state_dict(ema.shadow, cfg),
            "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict(),
        }
        payload.update(
            capture_training_metadata(
                next_step=step,
                cfg=cfg,
                loader_generator=loader_generator,
                epoch=epoch,
                batch_in_epoch=batch_in_epoch,
                epoch_generator_state=epoch_generator_state,
            )
        )
        return payload

    resume_metadata = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        load_checkpoint_state(model, ckpt["model"], cfg)
        adversary.load_state_dict(ckpt["adversary"])
        load_criterion_checkpoint_state(criterion, ckpt["criterion"])
        load_checkpoint_state(ema.shadow, ckpt["ema"], cfg)
        opt_g.load_state_dict(ckpt["opt_g"])
        opt_d.load_state_dict(ckpt["opt_d"])
        resume_metadata = load_training_metadata(ckpt, cfg)
        step = resume_metadata.next_step
        print(
            f"[imagegen] resumed from {args.resume} at next step {step}"
            + (" (legacy semantics)" if resume_metadata.legacy else "")
        )

    L = cfg.tokenizer.num_latent_tokens
    fixed_conditions = None
    if val_text_cache is not None and len(val_text_cache) > 0:
        g = torch.Generator().manual_seed(cfg.seed)
        count = min(32, len(val_text_cache))
        fixed_conditions = val_text_cache.take(
            torch.randperm(len(val_text_cache), generator=g)[:count]
        )

    def amp_ctx():
        return (
            torch.autocast(device.type, dtype=dtype)
            if dtype
            else contextlib.nullcontext()
        )

    model.train()
    t0 = time.time()
    if resume_metadata is not None and resume_metadata.data is not None:
        epoch = int(resume_metadata.data["epoch"])
        batch_in_epoch = int(resume_metadata.data["batch_in_epoch"])
        epoch_generator_state = resume_metadata.data[
            "epoch_generator_state"
        ].clone()
        data_iter = restore_data_iterator(
            loader, loader_generator, resume_metadata.data
        )
        assert resume_metadata.rng is not None
        restore_rng_state(resume_metadata.rng)
    else:
        data_iter, epoch_generator_state = start_data_iterator(
            loader, loader_generator
        )

    def next_training_batch():
        nonlocal data_iter, epoch, batch_in_epoch, epoch_generator_state
        try:
            batch = next(data_iter)
        except StopIteration:
            epoch += 1
            batch_in_epoch = 0
            data_iter, epoch_generator_state = start_data_iterator(
                loader, loader_generator
            )
            batch = next(data_iter)
        batch_in_epoch += 1
        return batch

    last_x: torch.Tensor | None = None
    while step < total_steps:
        lr = cosine_lr(step, total_steps, tc.lr, tc.min_lr, warmup_steps)
        for group in opt_g.param_groups:
            group["lr"] = lr

        # --- Generator: accumulate `accum` micro-batches into one optimizer step,
        # so a 12GB-bound micro batch trains at an `accum`x larger effective batch
        # (GAN/codebook need this; bs 8 alone mode-collapses the discriminator).
        opt_g.zero_grad(set_to_none=True)
        disc_inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        m: dict | None = None
        k = 0
        micro_batches = []
        for _ in range(accum):
            x, condition = next_training_batch()
            x = x.to(device, non_blocking=True)
            last_x = x
            # The loader yields list[str] captions or a batched EncodedText; the
            # model normalizes either, so we only need the batch size and a stable
            # <=32-row slice for sampling. EncodedText slices via .take().
            batch_conditions = len(condition)
            if fixed_conditions is None:
                head = slice(0, min(32, batch_conditions))
                fixed_conditions = (
                    condition.take(head)
                    if isinstance(condition, EncodedText)
                    else condition[head]
                )
            condition_drop = (
                torch.rand(batch_conditions, device=device) < cfg.ar.condition_dropout
            )
            k = sample_keep_tokens(L, tc.nested_dropout)
            micro_batches.append((x, condition, condition_drop, k))

        effective_examples = sum(x.shape[0] for x, _, _, _ in micro_batches)
        if effective_examples <= 0:
            raise RuntimeError("Gradient accumulation received an empty effective batch")

        batch_assignment_mean = None
        if accum > 1:
            assignment_sum = torch.zeros(
                cfg.quantizer.codebook_size, device=device, dtype=torch.float32
            )
            assignment_count = 0
            with torch.no_grad():
                for x, _, _, _ in micro_batches:
                    with amp_ctx():
                        micro_sum, micro_count = model.assignment_statistics(x)
                    if micro_count <= 0:
                        raise RuntimeError("Quantizer returned an empty micro-batch")
                    assignment_sum.add_(micro_sum)
                    assignment_count += micro_count
            if assignment_count <= 0:
                raise RuntimeError("Quantizer returned an empty effective batch")
            batch_assignment_mean = assignment_sum / assignment_count

        for x, condition, condition_drop, k in micro_batches:
            micro_weight = x.shape[0] / effective_examples
            with amp_ctx():
                out = model(
                    x,
                    condition,
                    keep_tokens=k,
                    condition_drop=condition_drop,
                    batch_assignment_mean=batch_assignment_mean,
                )
                g_loss = adversary.g_term(out.pixels.recon, step)
                loss, m = criterion(out, x, step, g_loss)
            (loss * micro_weight).backward()
            if adversary.active(step):
                disc_inputs.append((x, out.pixels.recon.detach()))

        # Drop a non-finite optimizer step rather than let one inf micro-batch
        # (bf16 / GAN spikes) NaN-poison the weights for the rest of the run.
        params = [p for g in opt_g.param_groups for p in g["params"]]
        total_norm = torch.nn.utils.clip_grad_norm_(
            params, tc.grad_clip if tc.grad_clip > 0 else float("inf")
        )
        if not bool(torch.isfinite(total_norm)):
            opt_g.zero_grad(set_to_none=True)
            step += 1
            continue
        opt_g.step()
        ema.update(model)

        # --- Discriminator step, accumulated over the same micro-batches.
        d_loss_val = 0.0
        if disc_inputs:
            opt_d.zero_grad(set_to_none=True)
            disc_examples = sum(real.shape[0] for real, _ in disc_inputs)
            for real, fake in disc_inputs:
                micro_weight = real.shape[0] / disc_examples
                with amp_ctx():
                    d_loss = adversary.d_loss(real, fake, step)
                (d_loss * micro_weight).backward()
                d_loss_val += d_loss.item() * micro_weight
            opt_d.step()

        step += 1
        assert m is not None
        if step % tc.log_every == 0:
            ips = step * accum * cfg.data.batch_size / (time.time() - t0)
            print(
                f"step {step}/{total_steps} | loss {m['loss'].item():.4f} | "
                f"rec_l2 {m['rec_l2'].item():.4f} lpips {m['rec_lp'].item():.4f} | "
                f"ntp {m['ntp'].item():.4f} ar_acc {m['ar_acc'].item():.3f} | "
                f"apr {m['apr_l2'].item():.4f} | d {d_loss_val:.4f} | "
                f"cb_ppl {m['cb_ppl'].item():.1f} cb_use {m['cb_use'].item():.2f} | "
                f"k {k} lr {lr:.2e} | {ips:.0f} img/s"
            )

        if step > 0 and step % tc.sample_every == 0:
            assert last_x is not None and fixed_conditions is not None
            model.eval()
            with torch.no_grad():
                grid_x = last_x[:32]
                ema_model = cast(ImageGen, ema.shadow)
                rec = ema_model.reconstruct(grid_x)
                gen = ema_model.generate(fixed_conditions)
            save_image(
                (torch.cat([grid_x, rec]) + 1) / 2,
                out_dir / "samples" / f"recon_{step:07d}.png",
                nrow=8,
            )
            save_image(
                (gen + 1) / 2, out_dir / "samples" / f"gen_{step:07d}.png", nrow=8
            )
            model.train()

        if step > 0 and step % tc.ckpt_every == 0:
            atomic_torch_save(checkpoint(), out_dir / "last.ckpt")

    atomic_torch_save(checkpoint(), out_dir / "last.ckpt")
    print(f"[imagegen] done at step {step}; checkpoint -> {out_dir / 'last.ckpt'}")


if __name__ == "__main__":
    main()
