"""Typed configuration loaded from YAML."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import get_type_hints

import yaml


@dataclass
class DataConfig:
    dataset: str = "hf_image_caption"
    root: str = "./data"
    image_size: int = 64
    channels: int = 3
    batch_size: int = 128
    num_workers: int = 2
    hf_name: str = ""
    hf_config: str | None = None
    revision: str | None = None  # pin a dataset commit/tag to freeze content + order
    train_split: str = "train"
    val_split: str = "validation"
    image_column: str = "image"
    caption_column: str = "caption"


@dataclass
class TextConfig:
    model_name: str = "Qwen/Qwen3.5-0.8B"
    revision: str | None = None  # pin an encoder commit/tag so cached features can't silently drift
    max_length: int = 128
    freeze: bool = True
    trust_remote_code: bool = False
    save_encoder_state: bool = False
    cache_dataset: bool = True
    cache_dir: str = "data/text_cache"
    cache_batch_size: int = 64
    cache_dtype: str = "float16"


@dataclass
class TokenizerConfig:
    patch_size: int = 4
    hidden_dim: int = 256
    enc_layers: int = 4
    dec_layers: int = 4
    num_heads: int = 4
    num_latent_tokens: int = 16  # L
    latent_dim: int = 16  # d


@dataclass
class QuantizerConfig:
    kind: str = "ibq"  # ibq | fsq
    codebook_size: int = 512  # K
    fsq_levels: list[int] = field(default_factory=lambda: [4, 4, 4, 4, 4])
    temperature: float = 1.0
    commit_weight: float = 1.0e-3  # lambda_reg
    entropy_weight: float = 0.01


@dataclass
class ARConfig:
    layers: int = 4
    hidden_dim: int = 256
    num_heads: int = 4
    condition_dropout: float = 0.1


@dataclass
class VFMConfig:
    enabled: bool = False
    model: str = "dinov2_vitl14"
    decoder_align_layer: int = 2  # k-th decoder layer for decoder alignment
    weight: float = 1.0  # lambda_sem


@dataclass
class LossConfig:
    recon_l2: float = 1.0
    recon_lpips: float = 0.0
    gan: float = 0.0
    lecam: float = 0.05
    apr_l2: float = 1.0
    apr_lpips: float = 0.0
    ntp: float = 0.1
    disc_start: int = 0  # generator sees GAN loss only after this step
    lpips_enabled: bool = False


@dataclass
class TrainConfig:
    epochs: int = 20
    lr: float = 1.0e-4
    min_lr: float = 1.0e-6
    beta1: float = 0.9
    beta2_tokenizer: float = 0.999
    beta2_ar: float = 0.95
    disc_lr: float = 1.0e-4
    ema_decay: float = 0.9999
    nested_dropout: float = 0.5  # probability of truncating decoder latents
    warmup_ratio: float = 0.0  # fraction of total steps for linear LR warmup
    grad_accum: int = 1  # micro-batches per optimizer step (effective batch = batch_size * grad_accum)
    grad_clip: float = 1.0
    log_every: int = 50
    sample_every: int = 1000
    ckpt_every: int = 2000
    out_dir: str = "runs/default"


@dataclass
class Config:
    run_name: str = "imagegen"
    seed: int = 42
    device: str = "auto"  # auto | cuda | mps | cpu
    amp: str = "auto"  # auto (bf16 on cuda, off elsewhere) | bf16 | off
    data: DataConfig = field(default_factory=DataConfig)
    text: TextConfig = field(default_factory=TextConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    quantizer: QuantizerConfig = field(default_factory=QuantizerConfig)
    ar: ARConfig = field(default_factory=ARConfig)
    vfm: VFMConfig = field(default_factory=VFMConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _build(cls, d: dict):
    # The field's declared type is the only source of truth for nesting: any
    # field annotated as a dataclass (DataConfig, TrainConfig, ...) recurses.
    # `get_type_hints` resolves the string annotations that `from __future__
    # import annotations` leaves on the fields.
    hints = get_type_hints(cls)
    valid = {f.name for f in fields(cls)}
    kwargs = {}
    for key, val in d.items():
        if key not in valid:
            raise KeyError(f"Unknown config key '{key}' for {cls.__name__}")
        ftype = hints[key]
        if is_dataclass(ftype) and isinstance(val, dict):
            kwargs[key] = _build(ftype, val)
        else:
            kwargs[key] = val
    return cls(**kwargs)


def _require_commit_sha(value: str | None, field_name: str):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{40}", value) is None:
        raise ValueError(
            f"{field_name} must be a full 40-character commit SHA when "
            "text.cache_dataset is enabled. Pin the external artifact to its "
            "resolved commit instead of a mutable branch or tag."
        )


def _require_int_at_least(value: object, field_name: str, minimum: int):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        if minimum == 1:
            requirement = "a positive integer"
        elif minimum == 0:
            requirement = "a nonnegative integer"
        else:
            requirement = f"an integer of at least {minimum}"
        raise ValueError(f"{field_name} must be {requirement}")


def _finite_number(value: object, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{field_name} must be a finite number")
    return float(value)


def _require_positive_number(value: object, field_name: str):
    if _finite_number(value, field_name) <= 0:
        raise ValueError(f"{field_name} must be greater than 0")


def _require_nonnegative_number(value: object, field_name: str):
    if _finite_number(value, field_name) < 0:
        raise ValueError(f"{field_name} must be greater than or equal to 0")


def _require_probability(value: object, field_name: str):
    numeric = _finite_number(value, field_name)
    if not 0 <= numeric <= 1:
        raise ValueError(f"{field_name} must be between 0 and 1 inclusive")


def _require_decay(value: object, field_name: str):
    numeric = _finite_number(value, field_name)
    if not 0 <= numeric < 1:
        raise ValueError(f"{field_name} must be at least 0 and less than 1")


def _validate(cfg: Config) -> Config:
    _require_int_at_least(cfg.seed, "seed", 0)
    if cfg.device not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("device must be one of: auto, cpu, cuda, mps")
    if cfg.amp not in {"auto", "bf16", "off"}:
        raise ValueError("amp must be one of: auto, bf16, off")
    if cfg.data.dataset not in {"hf_image_caption", "random"}:
        raise ValueError("data.dataset must be 'hf_image_caption' or 'random'")
    if cfg.text.cache_dtype not in {"float16", "bfloat16", "float32"}:
        raise ValueError(
            "text.cache_dtype must be one of: float16, bfloat16, float32"
        )
    for value, field_name in (
        (cfg.data.image_size, "data.image_size"),
        (cfg.data.channels, "data.channels"),
        (cfg.data.batch_size, "data.batch_size"),
        (cfg.text.max_length, "text.max_length"),
        (cfg.text.cache_batch_size, "text.cache_batch_size"),
    ):
        _require_int_at_least(value, field_name, 1)
    _require_int_at_least(cfg.data.num_workers, "data.num_workers", 0)
    if cfg.data.channels not in {1, 3}:
        raise ValueError("data.channels must be 1 or 3")

    for value, field_name in (
        (cfg.tokenizer.patch_size, "tokenizer.patch_size"),
        (cfg.tokenizer.hidden_dim, "tokenizer.hidden_dim"),
        (cfg.tokenizer.enc_layers, "tokenizer.enc_layers"),
        (cfg.tokenizer.dec_layers, "tokenizer.dec_layers"),
        (cfg.tokenizer.num_heads, "tokenizer.num_heads"),
        (cfg.tokenizer.num_latent_tokens, "tokenizer.num_latent_tokens"),
        (cfg.tokenizer.latent_dim, "tokenizer.latent_dim"),
        (cfg.ar.layers, "ar.layers"),
        (cfg.ar.hidden_dim, "ar.hidden_dim"),
        (cfg.ar.num_heads, "ar.num_heads"),
    ):
        _require_int_at_least(value, field_name, 1)
    if cfg.data.image_size % cfg.tokenizer.patch_size != 0:
        raise ValueError(
            "data.image_size must be divisible by tokenizer.patch_size"
        )
    if cfg.tokenizer.hidden_dim % cfg.tokenizer.num_heads != 0:
        raise ValueError(
            "tokenizer.hidden_dim must be divisible by tokenizer.num_heads"
        )
    if cfg.ar.hidden_dim % cfg.ar.num_heads != 0:
        raise ValueError("ar.hidden_dim must be divisible by ar.num_heads")

    _require_int_at_least(
        cfg.quantizer.codebook_size, "quantizer.codebook_size", 1
    )
    if cfg.quantizer.kind not in {"ibq", "fsq"}:
        raise ValueError("quantizer.kind must be 'ibq' or 'fsq'")
    if cfg.quantizer.kind == "fsq":
        if not cfg.quantizer.fsq_levels:
            raise ValueError("quantizer.fsq_levels must not be empty")
        for index, level in enumerate(cfg.quantizer.fsq_levels):
            _require_int_at_least(level, f"quantizer.fsq_levels[{index}]", 2)
        expected_size = math.prod(cfg.quantizer.fsq_levels)
        if cfg.quantizer.codebook_size != expected_size:
            raise ValueError(
                "quantizer.codebook_size must equal the product of "
                f"quantizer.fsq_levels ({expected_size}) for FSQ"
            )
    _require_positive_number(
        cfg.quantizer.temperature, "quantizer.temperature"
    )
    for value, field_name in (
        (cfg.quantizer.commit_weight, "quantizer.commit_weight"),
        (cfg.quantizer.entropy_weight, "quantizer.entropy_weight"),
    ):
        _require_nonnegative_number(value, field_name)
    for value, field_name in (
        (cfg.ar.condition_dropout, "ar.condition_dropout"),
        (cfg.train.nested_dropout, "train.nested_dropout"),
        (cfg.train.warmup_ratio, "train.warmup_ratio"),
    ):
        _require_probability(value, field_name)

    for value, field_name in (
        (cfg.train.epochs, "train.epochs"),
        (cfg.train.grad_accum, "train.grad_accum"),
        (cfg.train.log_every, "train.log_every"),
        (cfg.train.sample_every, "train.sample_every"),
        (cfg.train.ckpt_every, "train.ckpt_every"),
    ):
        _require_int_at_least(value, field_name, 1)
    _require_positive_number(cfg.train.lr, "train.lr")
    _require_nonnegative_number(cfg.train.min_lr, "train.min_lr")
    _require_positive_number(cfg.train.disc_lr, "train.disc_lr")
    if cfg.train.min_lr > cfg.train.lr:
        raise ValueError("train.min_lr must not exceed train.lr")
    for value, field_name in (
        (cfg.train.beta1, "train.beta1"),
        (cfg.train.beta2_tokenizer, "train.beta2_tokenizer"),
        (cfg.train.beta2_ar, "train.beta2_ar"),
        (cfg.train.ema_decay, "train.ema_decay"),
    ):
        _require_decay(value, field_name)
    _require_nonnegative_number(cfg.train.grad_clip, "train.grad_clip")

    _require_int_at_least(cfg.loss.disc_start, "loss.disc_start", 0)
    for value, field_name in (
        (cfg.loss.recon_l2, "loss.recon_l2"),
        (cfg.loss.recon_lpips, "loss.recon_lpips"),
        (cfg.loss.gan, "loss.gan"),
        (cfg.loss.lecam, "loss.lecam"),
        (cfg.loss.apr_l2, "loss.apr_l2"),
        (cfg.loss.apr_lpips, "loss.apr_lpips"),
        (cfg.loss.ntp, "loss.ntp"),
        (cfg.vfm.weight, "vfm.weight"),
    ):
        _require_nonnegative_number(value, field_name)

    if cfg.vfm.enabled:
        _require_int_at_least(
            cfg.vfm.decoder_align_layer, "vfm.decoder_align_layer", 0
        )
        if cfg.vfm.decoder_align_layer >= cfg.tokenizer.dec_layers:
            raise ValueError(
                "vfm.decoder_align_layer must be less than tokenizer.dec_layers"
            )

    if cfg.text.cache_dataset and cfg.text.model_name != "__tiny__":
        _require_commit_sha(cfg.text.revision, "text.revision")
        if cfg.data.dataset == "hf_image_caption":
            _require_commit_sha(cfg.data.revision, "data.revision")
    return cfg


def load_config(path: str | Path) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return _validate(_build(Config, raw))
