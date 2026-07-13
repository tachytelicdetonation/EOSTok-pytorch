"""Measure an official LlamaGen VQ tokenizer on the crispness probe subset."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from .crispness_probe import (
    FixedImageSubset,
    _nonnegative_int,
    _positive_int,
    image_edges,
    image_laplacian,
)
from .provenance import git_identity, normalized_hash, sha256_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--llamagen-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--subset", type=_positive_int, default=16)
    parser.add_argument("--batch-size", type=_positive_int, default=8)
    parser.add_argument("--image-size", type=_positive_int, default=256)
    parser.add_argument("--seed", type=_nonnegative_int, default=42)
    parser.add_argument("--out-dir", default="runs/pretrained_tokenizer_probe")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.subset < args.batch_size:
        parser.error("--subset must be at least --batch-size")

    parquet_path = Path(args.parquet).resolve()
    llamagen_root = Path(args.llamagen_root).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    provenance: dict[str, object] = {
        "imagegen_source": git_identity(Path(__file__).resolve().parents[2]),
        "llamagen_source": git_identity(llamagen_root),
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": sha256_file(checkpoint_path),
        },
        "parquet": {
            "path": str(parquet_path),
            "sha256": sha256_file(parquet_path),
        },
    }
    argument_payload = {
        **vars(args),
        "parquet": str(parquet_path),
        "llamagen_root": str(llamagen_root),
        "checkpoint": str(checkpoint_path),
    }
    provenance["config_sha256"] = normalized_hash(argument_payload)
    run_id = normalized_hash(provenance)[:16]
    out_dir = Path(args.out_dir) / run_id
    if out_dir.exists():
        raise FileExistsError(
            f"Probe run already exists: {out_dir}. Choose another --out-dir."
        )

    sys.path.insert(0, str(llamagen_root))
    from datasets import load_dataset
    VQ_models = importlib.import_module(
        "tokenizer.tokenizer_image.vq_model"
    ).VQ_models

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_dataset("parquet", data_files=str(parquet_path), split="train")
    count = min(args.subset, len(dataset))
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    subset = FixedImageSubset(dataset, indices, "image", args.image_size)
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False)

    model = VQ_models["VQ-16"](codebook_size=16384, codebook_embed_dim=8).to(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    weights = checkpoint.get("ema", checkpoint.get("model", checkpoint))
    model.load_state_dict(weights)
    model.eval()

    start = time.time()
    predictions = []
    targets = []
    observed_codes = []
    with torch.no_grad():
        for images in loader:
            images = images.to(device)
            latent, _, (_, _, code_indices) = model.encode(images)
            reconstruction = model.decode_code(code_indices, latent.shape)
            reconstruction = F.interpolate(
                reconstruction,
                size=(args.image_size, args.image_size),
                mode="bicubic",
                align_corners=False,
            ).clamp(-1, 1)
            predictions.append(reconstruction.cpu())
            targets.append(images.cpu())
            observed_codes.append(code_indices.cpu().reshape(-1))

    reconstruction = torch.cat(predictions)
    images = torch.cat(targets)
    code_indices = torch.cat(observed_codes)

    prediction_01 = (reconstruction + 1) / 2
    target_01 = (images + 1) / 2
    mse = F.mse_loss(prediction_01, target_01)
    pred_edges = image_edges(reconstruction)
    target_edges = image_edges(images)
    pred_laplacian = image_laplacian(reconstruction)
    target_laplacian = image_laplacian(images)
    metrics = {
        "model": "FoundationVision/LlamaGen vq_ds16_c2i",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "tokens_per_image": int(code_indices.numel() // len(subset)),
        "mse": float(mse),
        "psnr": float(-10 * torch.log10(mse.clamp_min(1e-12))),
        "l1": float(F.l1_loss(reconstruction, images)),
        "edge_l1": float(F.l1_loss(pred_edges, target_edges)),
        "edge_ratio": float(pred_edges.mean() / target_edges.mean().clamp_min(1e-8)),
        "laplacian_ratio": float(
            pred_laplacian.var() / target_laplacian.var().clamp_min(1e-8)
        ),
        "unique_codes": int(code_indices.unique().numel()),
        "elapsed_seconds": time.time() - start,
        "run_id": run_id,
        "provenance": provenance,
    }
    print(json.dumps(metrics), flush=True)
    out_dir.mkdir(parents=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True)
    )
    grid = torch.cat([images[:16], reconstruction[:16]]).add(1).div(2)
    save_image(grid, out_dir / "reconstruction.png", nrow=8)


if __name__ == "__main__":
    main()
