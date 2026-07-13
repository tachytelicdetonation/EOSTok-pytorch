"""Synthetic GPU smoke test for a complete end-to-end ImageGen config."""

from __future__ import annotations

import argparse
import json

import torch

from ..config import load_config
from ..models import ImageGen
from ..objectives import Adversary, ImageGenCriterion
from ..text import EncodedText


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--batch-size", type=_positive_int, default=1)
    parser.add_argument("--text-length", type=_positive_int, default=8)
    parser.add_argument("--text-dim", type=_positive_int, default=1024)
    parser.add_argument("--full-objective", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if not torch.cuda.is_available():
        raise RuntimeError("e2e_config_smoke requires CUDA")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = ImageGen(
        cfg,
        load_text_encoder=False,
        text_encoder_dim=args.text_dim,
    ).to(device)
    criterion = ImageGenCriterion(cfg).to(device) if args.full_objective else None
    adversary = Adversary(cfg).to(device) if args.full_objective else None
    images = torch.randn(
        args.batch_size,
        cfg.data.channels,
        cfg.data.image_size,
        cfg.data.image_size,
        device=device,
    )
    condition = EncodedText(
        torch.randn(
            args.batch_size,
            args.text_length,
            args.text_dim,
            device=device,
        ),
        torch.ones(
            args.batch_size,
            args.text_length,
            dtype=torch.bool,
            device=device,
        ),
    )

    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(images, condition)
        if criterion is not None and adversary is not None:
            step = cfg.loss.disc_start
            loss, _ = criterion(
                output,
                images,
                step,
                adversary.g_term(output.pixels.recon, step),
            )
        else:
            loss = (
                output.pixels.recon.square().mean()
                + output.pixels.apr.square().mean()
                + output.reg_losses.ntp
                + cfg.quantizer.commit_weight * output.reg_losses.commit
                + cfg.quantizer.entropy_weight * output.reg_losses.entropy
            )
    loss.backward()
    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    finite_gradients = all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
    payload = {
        "config": args.config,
        "batch_size": args.batch_size,
        "full_objective": args.full_objective,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "loss": float(loss.detach()),
        "hard_perplexity": float(output.metrics.codebook_ppl),
        "soft_perplexity": float(output.metrics.codebook_soft_ppl),
        "codebook_usage": float(output.metrics.codebook_usage),
        "gradient_tensors": len(gradients),
        "finite_gradients": finite_gradients,
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 1024**3,
    }
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
