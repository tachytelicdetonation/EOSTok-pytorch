"""Fast tokenizer-only probes for diagnosing soft ImageGen samples.

The full caption-conditioned AR loop is deliberately excluded.  A model that
cannot sharply reconstruct a fixed image subset from ground-truth codes cannot
produce sharp samples, so this probe isolates the encoder, bottleneck, decoder,
and reconstruction objective first.

Example::

    python -m imagegen.experiments.crispness_probe \
      --parquet /workspace/dataset/320px/train-00000-of-00001.parquet \
      --arch transformer --bottleneck continuous --steps 400
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image

from ..models.quantizer import IBQQuantizer
from ..models.tokenizer import Block, Decoder1D, Encoder1D, decoder_attn_mask
from .provenance import git_identity, normalized_hash, sha256_file


@dataclass(frozen=True)
class ProbeMetrics:
    step: int
    loss: float
    mse: float
    psnr: float
    l1: float
    edge_l1: float
    edge_ratio: float
    laplacian_ratio: float
    codebook_perplexity: float
    codebook_soft_perplexity: float
    codebook_usage: float
    elapsed_seconds: float


class FixedImageSubset(Dataset):
    """A deterministic, augmentation-free subset of a Hugging Face dataset."""

    def __init__(
        self,
        dataset,
        indices: list[int],
        image_column: str,
        image_size: int,
    ) -> None:
        self.dataset = dataset
        self.indices = indices
        self.image_column = image_column
        self.transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize([0.5] * 3, [0.5] * 3),
            ]
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> torch.Tensor:
        image = self.dataset[self.indices[index]][self.image_column].convert("RGB")
        return self.transform(image)


class UpsampleBlock(nn.Module):
    """Learn local detail while doubling spatial resolution."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = min(32, out_channels)
        while out_channels % groups != 0:
            groups -= 1
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SpatialDecoder1D(nn.Module):
    """EOSTok mask-token transformer followed by a local upsampling head.

    The baseline predicts all pixels of each 16x16 patch independently through
    one linear layer and only mixes neighboring pixels once at the end.  This
    variant reshapes mask-token states into their 2D grid and learns detail with
    overlapping 3x3 convolutions at every upsampling scale.
    """

    def __init__(
        self,
        image_size: int,
        patch_size: int,
        channels: int,
        hidden_dim: int,
        depth: int,
        num_heads: int,
        num_latent_tokens: int,
        latent_dim: int,
    ) -> None:
        super().__init__()
        if patch_size < 1 or patch_size & (patch_size - 1):
            raise ValueError("SpatialDecoder1D requires a power-of-two patch size")
        self.grid = image_size // patch_size
        self.num_patches = self.grid**2
        self.latent_in = nn.Linear(latent_dim, hidden_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.patch_pos = nn.Parameter(torch.zeros(1, self.num_patches, hidden_dim))
        self.latent_pos = nn.Parameter(torch.zeros(1, num_latent_tokens, hidden_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.normal_(self.patch_pos, std=0.02)
        nn.init.normal_(self.latent_pos, std=0.02)

        self.blocks = nn.ModuleList([Block(hidden_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(hidden_dim)
        stem_channels = min(hidden_dim, 256)
        self.spatial_in = nn.Conv2d(hidden_dim, stem_channels, 3, padding=1)
        upsample: list[nn.Module] = []
        current = stem_channels
        for _ in range(int(math.log2(patch_size))):
            out_channels = max(32, current // 2)
            upsample.append(UpsampleBlock(current, out_channels))
            current = out_channels
        self.upsample = nn.Sequential(*upsample)
        self.out = nn.Conv2d(current, channels, 3, padding=1)
        self._mask_cache: dict[int, torch.Tensor] = {}

    def _mask_for(self, k: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if k not in self._mask_cache:
            self._mask_cache[k] = decoder_attn_mask(k, self.num_patches)
        return self._mask_cache[k].to(device=device, dtype=dtype)

    def forward(self, z_q: torch.Tensor) -> tuple[torch.Tensor, None]:
        batch, k, _ = z_q.shape
        latents = self.latent_in(z_q) + self.latent_pos[:, :k]
        masks = self.mask_token.expand(batch, self.num_patches, -1) + self.patch_pos
        sequence = torch.cat([latents, masks], dim=1)
        mask = self._mask_for(k, sequence.device, sequence.dtype)
        for block in self.blocks:
            sequence = block(sequence, mask)
        patches = self.norm(sequence[:, k:])
        spatial = patches.transpose(1, 2).reshape(
            batch, patches.shape[-1], self.grid, self.grid
        )
        return self.out(self.upsample(self.spatial_in(spatial))), None


class FiniteScalarQuantizer(nn.Module):
    """Small optimization-free FSQ control for tokenizer diagnosis.

    This is intentionally scoped to the probe.  It tests whether replacing the
    learned IBQ codebook with independently rounded scalar levels avoids hard
    assignment collapse at the same nominal vocabulary size.
    """

    def __init__(self, latent_dim: int, levels: tuple[int, ...]) -> None:
        super().__init__()
        if not levels or any(level < 2 for level in levels):
            raise ValueError("FSQ levels must contain integers >= 2")
        self.levels = levels
        self.codebook_size = math.prod(levels)
        self.project_in = nn.Linear(latent_dim, len(levels))
        self.project_out = nn.Linear(len(levels), latent_dim)
        level_tensor = torch.tensor(levels, dtype=torch.long)
        strides = torch.cumprod(
            torch.cat([torch.ones(1, dtype=torch.long), level_tensor[:-1]]),
            dim=0,
        )
        self.level_tensor: torch.Tensor
        self.strides: torch.Tensor
        self.register_buffer("level_tensor", level_tensor, persistent=False)
        self.register_buffer("strides", strides, persistent=False)

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        continuous = torch.tanh(self.project_in(z.float()))
        levels = self.level_tensor.to(device=z.device, dtype=continuous.dtype)
        scaled = (continuous + 1) * (levels - 1) / 2
        rounded = scaled.round().clamp_min(0)
        rounded = torch.minimum(rounded, levels - 1)
        quantized_scaled = scaled + (rounded - scaled).detach()
        quantized = 2 * quantized_scaled / (levels - 1) - 1
        z_q = self.project_out(quantized).to(z.dtype)

        with torch.no_grad():
            indices = (rounded.long() * self.strides).sum(dim=-1)
            counts = torch.bincount(
                indices.reshape(-1), minlength=self.codebook_size
            ).float()
            probabilities = counts[counts > 0] / counts.sum()
            perplexity = (-(probabilities * probabilities.log()).sum()).exp()
            usage = (counts > 0).float().mean()
            zero = z.new_zeros(())
        return {
            "z_q": z_q,
            "indices": indices,
            "commit_loss": zero,
            "entropy_loss": zero,
            "perplexity": perplexity,
            "soft_perplexity": perplexity,
            "usage": usage,
        }


class TokenizerProbe(nn.Module):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        self.bottleneck = args.bottleneck
        self.encoder = Encoder1D(
            args.image_size,
            args.patch_size,
            3,
            args.hidden_dim,
            args.enc_layers,
            args.num_heads,
            args.num_latents,
            args.latent_dim,
        )
        decoder_type = Decoder1D if args.arch == "transformer" else SpatialDecoder1D
        self.decoder = decoder_type(
            args.image_size,
            args.patch_size,
            3,
            args.hidden_dim,
            args.dec_layers,
            args.num_heads,
            args.num_latents,
            args.latent_dim,
        )
        if args.bottleneck == "ibq":
            self.quantizer: nn.Module | None = IBQQuantizer(
                args.codebook_size, args.latent_dim, args.temperature
            )
        elif args.bottleneck == "fsq":
            self.quantizer = FiniteScalarQuantizer(
                args.latent_dim, args.fsq_levels
            )
        else:
            self.quantizer = None

    def forward(self, x: torch.Tensor):
        z, _ = self.encoder(x)
        if self.quantizer is None:
            z_q = F.normalize(z.float(), dim=-1).to(z.dtype)
            zero = x.new_zeros(())
            perplexity = zero
            soft_perplexity = zero
            usage = zero
            commit = zero
            entropy = zero
        else:
            quant = self.quantizer(z)
            z_q = quant["z_q"]
            perplexity = quant["perplexity"]
            soft_perplexity = quant["soft_perplexity"]
            usage = quant["usage"]
            commit = quant["commit_loss"]
            entropy = quant["entropy_loss"]
        reconstruction, _ = self.decoder(z_q)
        return reconstruction, commit, entropy, perplexity, soft_perplexity, usage


def _depthwise_kernel(values: list[list[float]], x: torch.Tensor) -> torch.Tensor:
    kernel = x.new_tensor(values).view(1, 1, 3, 3)
    return kernel.expand(x.shape[1], 1, 3, 3)


def image_edges(x: torch.Tensor) -> torch.Tensor:
    kx = _depthwise_kernel(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], x
    )
    ky = _depthwise_kernel(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], x
    )
    gx = F.conv2d(x, kx, padding=1, groups=x.shape[1])
    gy = F.conv2d(x, ky, padding=1, groups=x.shape[1])
    return torch.sqrt(gx.square() + gy.square() + 1e-8)


def image_laplacian(x: torch.Tensor) -> torch.Tensor:
    kernel = _depthwise_kernel(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], x
    )
    return F.conv2d(x, kernel, padding=1, groups=x.shape[1])


def infinite_batches(loader: DataLoader) -> Iterator[torch.Tensor]:
    while True:
        yield from loader


def build_dataset(args: argparse.Namespace) -> FixedImageSubset:
    from datasets import load_dataset

    if args.parquet:
        dataset = load_dataset("parquet", data_files=args.parquet, split="train")
    else:
        dataset = load_dataset(
            args.dataset,
            args.dataset_config,
            split=args.split,
            revision=args.dataset_revision,
        )
    count = min(args.subset, len(dataset))
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    return FixedImageSubset(dataset, indices, args.image_column, args.image_size)


def evaluate(
    model: TokenizerProbe,
    images: torch.Tensor,
    step: int,
    loss_value: float,
    start_time: float,
) -> tuple[ProbeMetrics, torch.Tensor]:
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=images.is_cuda):
        reconstruction, _, _, perplexity, soft_perplexity, usage = model(images)
    prediction = reconstruction.float().clamp(-1, 1)
    target = images.float()
    mse = F.mse_loss((prediction + 1) / 2, (target + 1) / 2)
    l1 = F.l1_loss(prediction, target)
    pred_edges = image_edges(prediction)
    target_edges = image_edges(target)
    edge_l1 = F.l1_loss(pred_edges, target_edges)
    edge_ratio = pred_edges.mean() / target_edges.mean().clamp_min(1e-8)
    pred_lap = image_laplacian(prediction)
    target_lap = image_laplacian(target)
    laplacian_ratio = pred_lap.var() / target_lap.var().clamp_min(1e-8)
    metrics = ProbeMetrics(
        step=step,
        loss=loss_value,
        mse=float(mse),
        psnr=float(-10 * torch.log10(mse.clamp_min(1e-12))),
        l1=float(l1),
        edge_l1=float(edge_l1),
        edge_ratio=float(edge_ratio),
        laplacian_ratio=float(laplacian_ratio),
        codebook_perplexity=float(perplexity),
        codebook_soft_perplexity=float(soft_perplexity),
        codebook_usage=float(usage),
        elapsed_seconds=time.time() - start_time,
    )
    model.train()
    return metrics, prediction


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than 0")
    return parsed


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be finite and at least 0")
    return parsed


def _fsq_levels(value: str) -> tuple[int, ...]:
    try:
        levels = tuple(int(level) for level in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "must be comma-separated integers >= 2"
        ) from exc
    if not levels or any(level < 2 for level in levels):
        raise argparse.ArgumentTypeError(
            "must be comma-separated integers >= 2"
        )
    return levels


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet")
    parser.add_argument(
        "--dataset",
        default="tachytelicdetonation/imagewoof-gemma4-31b-captions-multires",
    )
    parser.add_argument("--dataset-config", default="320px")
    parser.add_argument("--dataset-revision")
    parser.add_argument("--split", default="train")
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--subset", type=_positive_int, default=128)
    parser.add_argument("--image-size", type=_positive_int, default=256)
    parser.add_argument("--batch-size", type=_positive_int, default=8)
    parser.add_argument("--workers", type=_nonnegative_int, default=4)
    parser.add_argument("--steps", type=_positive_int, default=400)
    parser.add_argument("--eval-every", type=_positive_int, default=50)
    parser.add_argument("--seed", type=_nonnegative_int, default=42)
    parser.add_argument("--arch", choices=["transformer", "spatial"], default="transformer")
    parser.add_argument(
        "--bottleneck",
        choices=["continuous", "ibq", "fsq"],
        default="continuous",
    )
    parser.add_argument("--loss", choices=["mse", "l1-edge"], default="mse")
    parser.add_argument("--edge-weight", type=_nonnegative_float, default=0.1)
    parser.add_argument("--hidden-dim", type=_positive_int, default=384)
    parser.add_argument("--enc-layers", type=_positive_int, default=6)
    parser.add_argument("--dec-layers", type=_positive_int, default=6)
    parser.add_argument("--num-heads", type=_positive_int, default=6)
    parser.add_argument("--patch-size", type=_positive_int, default=16)
    parser.add_argument("--num-latents", type=_positive_int, default=128)
    parser.add_argument("--latent-dim", type=_positive_int, default=64)
    parser.add_argument("--codebook-size", type=_positive_int, default=1024)
    parser.add_argument(
        "--fsq-levels",
        type=_fsq_levels,
        default=(4, 4, 4, 4, 4),
        help="Comma-separated scalar levels; the default has 4^5=1024 codes.",
    )
    parser.add_argument("--temperature", type=_positive_float, default=1.0)
    parser.add_argument("--commit-weight", type=_nonnegative_float, default=1e-3)
    parser.add_argument("--entropy-weight", type=_nonnegative_float, default=0.01)
    parser.add_argument("--lr", type=_positive_float, default=3e-4)
    parser.add_argument("--grad-clip", type=_nonnegative_float, default=1.0)
    parser.add_argument(
        "--init-reconstruction-checkpoint",
        help="Load only encoder/decoder weights from a prior probe checkpoint.",
    )
    parser.add_argument(
        "--checkpoint-out",
        help="Optional path for the final probe state_dict.",
    )
    parser.add_argument("--out-dir", default="runs/crispness_probe")
    return parser


def probe_run_identity(
    args: argparse.Namespace,
    dataset: FixedImageSubset,
) -> tuple[dict[str, object], dict[str, object], str, Path | None]:
    argument_payload: dict[str, object] = vars(args).copy()
    argument_payload["fsq_levels"] = list(args.fsq_levels)
    init_checkpoint_path = None
    if args.init_reconstruction_checkpoint:
        init_checkpoint_path = Path(
            args.init_reconstruction_checkpoint
        ).resolve()
        argument_payload["init_reconstruction_checkpoint"] = str(
            init_checkpoint_path
        )

    input_identity = (
        {
            "kind": "parquet",
            "path": str(Path(args.parquet).resolve()),
            "sha256": sha256_file(args.parquet),
        }
        if args.parquet
        else {
            "kind": "huggingface",
            "dataset": args.dataset,
            "config": args.dataset_config,
            "revision": args.dataset_revision,
            "split": args.split,
        }
    )
    provenance: dict[str, object] = {
        "source": git_identity(Path(__file__).resolve().parents[2]),
        "config_sha256": normalized_hash(argument_payload),
        "input": input_identity,
        "subset_indices_sha256": normalized_hash(dataset.indices),
    }
    if init_checkpoint_path is not None:
        provenance["init_reconstruction_checkpoint"] = {
            "path": str(init_checkpoint_path),
            "sha256": sha256_file(init_checkpoint_path),
        }

    run_id = normalized_hash(provenance)[:16]
    return argument_payload, provenance, run_id, init_checkpoint_path


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.hidden_dim % args.num_heads:
        parser.error("--hidden-dim must be divisible by --num-heads")
    if args.image_size % args.patch_size:
        parser.error("--image-size must be divisible by --patch-size")
    if args.subset < args.batch_size:
        parser.error("--subset must be at least --batch-size")
    if not args.parquet and not args.dataset_revision:
        parser.error("--dataset-revision is required without --parquet")
    if (
        args.bottleneck == "fsq"
        and args.codebook_size != math.prod(args.fsq_levels)
    ):
        parser.error("--codebook-size must equal the product of --fsq-levels")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = build_dataset(args)
    (
        argument_payload,
        provenance,
        run_id,
        init_checkpoint_path,
    ) = probe_run_identity(args, dataset)
    out_dir = Path(args.out_dir) / run_id
    if out_dir.exists():
        raise FileExistsError(
            f"Probe run already exists: {out_dir}. Choose another --out-dir."
        )


    # Dataset identity and deterministic subset were resolved before output creation.
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        drop_last=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    fixed_loader = DataLoader(dataset, batch_size=min(16, len(dataset)), shuffle=False)
    fixed_images = next(iter(fixed_loader)).to(device)
    batches = infinite_batches(loader)

    model = TokenizerProbe(args).to(device)
    if init_checkpoint_path is not None:
        checkpoint = torch.load(
            init_checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        state = checkpoint.get("model", checkpoint)
        reconstruction_state = {
            key: value
            for key, value in state.items()
            if key.startswith(("encoder.", "decoder."))
        }
        incompatible = model.load_state_dict(reconstruction_state, strict=False)
        unexpected = list(incompatible.unexpected_keys)
        missing_non_quantizer = [
            key
            for key in incompatible.missing_keys
            if not key.startswith("quantizer.")
        ]
        if unexpected or missing_non_quantizer:
            raise RuntimeError(
                "Incompatible reconstruction checkpoint: "
                f"unexpected={unexpected}, missing={missing_non_quantizer}"
            )
        print(
            json.dumps(
                {
                    "initialized_reconstruction_from": str(init_checkpoint_path),
                    "loaded_tensors": len(reconstruction_state),
                    "fresh_quantizer_tensors": len(incompatible.missing_keys),
                }
            ),
            flush=True,
        )
    out_dir.mkdir(parents=True)
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "arguments": argument_payload,
                "provenance": provenance,
            },
            indent=2,
            sort_keys=True,
        )
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(json.dumps({"device": str(device), "parameters": parameter_count, **vars(args)}))

    start_time = time.time()
    last_loss = float("nan")
    metrics_path = out_dir / "metrics.jsonl"
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            metrics, reconstruction = evaluate(
                model, fixed_images, step, last_loss, start_time
            )
            payload = asdict(metrics)
            print(json.dumps(payload), flush=True)
            with metrics_path.open("a") as handle:
                handle.write(json.dumps(payload) + "\n")
            grid = torch.cat([fixed_images.float(), reconstruction]).add(1).div(2)
            save_image(grid, out_dir / f"reconstruction_{step:05d}.png", nrow=8)
        if step == args.steps:
            break

        images = next(batches).to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        amp = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else contextlib.nullcontext()
        )
        with amp:
            reconstruction, commit, entropy, _, _, _ = model(images)
            mse = F.mse_loss(reconstruction, images)
            l1 = F.l1_loss(reconstruction, images)
            edge = F.l1_loss(
                image_edges(reconstruction.float()),
                image_edges(images.float()),
            )
            if args.loss == "mse":
                reconstruction_loss = mse
            else:
                reconstruction_loss = (
                    0.5 * mse + 0.5 * l1 + args.edge_weight * edge
                )
            loss = (
                reconstruction_loss
                + args.commit_weight * commit
                + args.entropy_weight * entropy
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        last_loss = float(loss.detach())

    if args.checkpoint_out:
        checkpoint_path = Path(args.checkpoint_out)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "config": argument_payload,
                "provenance": provenance,
                "run_id": run_id,
            },
            checkpoint_path,
        )


if __name__ == "__main__":
    main()
