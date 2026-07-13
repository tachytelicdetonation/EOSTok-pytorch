"""Offline regression tests for pinned and safely loaded external artifacts.

Run:  python tests/test_artifacts.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from imagegen.config import Config, load_config
from imagegen.objectives.vfm import DINOV2_REPO_REF, VFMAligner
from imagegen.text.cache import caption_cache_path, load_caption_cache
from imagegen.text.conditioner import TextConditioner


MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
DATASET_REVISION = "d66fc7c245b81d11e525459b538e5929b9c383a7"
DINOV2_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"


def _load_yaml(raw: dict):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.yaml"
        path.write_text(json.dumps(raw))
        return load_config(path)


def _minimal_valid_config() -> dict[str, dict[str, object]]:
    return {
        "data": {"dataset": "random"},
        "text": {"model_name": "__tiny__", "cache_dataset": False},
    }


def _assert_semantic_config_error(
    section: str,
    field: str,
    value: object,
) -> None:
    raw = _minimal_valid_config()
    raw.setdefault(section, {})[field] = value
    try:
        _load_yaml(raw)
    except ValueError as exc:
        assert f"{section}.{field}" in str(exc)
    else:
        raise AssertionError(f"invalid {section}.{field}={value!r} should be rejected")


def _assert_top_level_config_error(field: str, value: object) -> None:
    raw: dict[str, object] = dict(_minimal_valid_config())
    raw[field] = value  # pyrefly: ignore[bad-assignment]
    try:
        _load_yaml(raw)
    except ValueError as exc:
        assert field in str(exc)
    else:
        raise AssertionError(f"invalid {field}={value!r} should be rejected")


def test_data_and_text_sizes_must_be_usable():
    for section, field, value in (
        ("data", "image_size", 0),
        ("data", "channels", 0),
        ("data", "batch_size", 0),
        ("data", "num_workers", -1),
        ("text", "max_length", 0),
        ("text", "cache_batch_size", 0),
    ):
        _assert_semantic_config_error(section, field, value)


def test_model_dimensions_must_be_positive_and_compatible():
    for section, field, value in (
        ("tokenizer", "patch_size", 0),
        ("tokenizer", "hidden_dim", 0),
        ("tokenizer", "enc_layers", 0),
        ("tokenizer", "dec_layers", 0),
        ("tokenizer", "num_heads", 0),
        ("tokenizer", "num_latent_tokens", 0),
        ("tokenizer", "latent_dim", 0),
        ("ar", "layers", 0),
        ("ar", "hidden_dim", 0),
        ("ar", "num_heads", 0),
        ("tokenizer", "hidden_dim", 10),
        ("ar", "hidden_dim", 10),
        ("data", "image_size", 63),
    ):
        _assert_semantic_config_error(section, field, value)


def test_quantizer_and_probability_values_must_be_valid():
    for section, field, value in (
        ("quantizer", "codebook_size", 0),
        ("quantizer", "temperature", 0.0),
        ("ar", "condition_dropout", -0.1),
        ("ar", "condition_dropout", 1.1),
        ("train", "nested_dropout", -0.1),
        ("train", "nested_dropout", 1.1),
        ("train", "warmup_ratio", -0.1),
        ("train", "warmup_ratio", 1.1),
    ):
        _assert_semantic_config_error(section, field, value)
    for field, value in (
        ("commit_weight", -0.1),
        ("entropy_weight", float("nan")),
    ):
        _assert_semantic_config_error("quantizer", field, value)


def test_runtime_enums_and_objective_weights_must_be_valid():
    for field, value in (
        ("seed", -1),
        ("device", "gpu"),
        ("amp", "bf61"),
    ):
        _assert_top_level_config_error(field, value)

    for section, field, value in (
        ("data", "dataset", "mystery"),
        ("data", "channels", 2),
        ("text", "cache_dtype", "float8"),
        ("loss", "disc_start", -1),
        ("loss", "recon_l2", -0.1),
        ("loss", "recon_lpips", float("nan")),
        ("loss", "gan", -0.1),
        ("loss", "lecam", float("inf")),
        ("loss", "apr_l2", -0.1),
        ("loss", "apr_lpips", float("nan")),
        ("loss", "ntp", float("nan")),
        ("vfm", "weight", -0.1),
    ):
        _assert_semantic_config_error(section, field, value)


def test_training_and_vfm_values_must_be_valid():
    for section, field, value in (
        ("train", "epochs", 0),
        ("train", "grad_accum", 0),
        ("train", "log_every", 0),
        ("train", "sample_every", 0),
        ("train", "ckpt_every", 0),
        ("train", "lr", 0.0),
        ("train", "min_lr", -1.0),
        ("train", "disc_lr", 0.0),
        ("train", "lr", 1.0e-7),
        ("train", "beta1", -0.1),
        ("train", "beta1", 1.0),
        ("train", "beta2_tokenizer", 1.0),
        ("train", "beta2_ar", 1.0),
        ("train", "ema_decay", -0.1),
        ("train", "ema_decay", 1.0),
        ("train", "grad_clip", -0.1),
    ):
        _assert_semantic_config_error(section, field, value)

    clipping_disabled = _minimal_valid_config()
    clipping_disabled["train"] = {"grad_clip": 0.0}
    assert _load_yaml(clipping_disabled).train.grad_clip == 0.0

    for invalid_layer in (-1, 4):
        raw = _minimal_valid_config()
        raw["vfm"] = {"enabled": True, "decoder_align_layer": invalid_layer}
        try:
            _load_yaml(raw)
        except ValueError as exc:
            assert "vfm.decoder_align_layer" in str(exc)
        else:
            raise AssertionError("VFM alignment layer must index a decoder layer")


def test_cache_configs_require_immutable_revisions():
    base: dict[str, dict[str, object]] = {
        "data": {
            "dataset": "hf_image_caption",
            "hf_name": "example/dataset",
            "revision": DATASET_REVISION,
        },
        "text": {
            "model_name": "example/model",
            "revision": MODEL_REVISION,
            "cache_dataset": True,
        },
    }
    cfg = _load_yaml(base)
    assert cfg.text.revision == MODEL_REVISION
    assert cfg.data.revision == DATASET_REVISION

    for section, revision in (
        ("text", None),
        ("text", "main"),
        ("text", 123),
        ("data", None),
        ("data", "latest"),
    ):
        invalid = {key: dict(value) for key, value in base.items()}
        invalid[section]["revision"] = revision
        try:
            _load_yaml(invalid)
        except ValueError as exc:
            assert f"{section}.revision" in str(exc)
            assert "40-character commit SHA" in str(exc)
        else:
            raise AssertionError(f"mutable {section} revision should be rejected")


def test_imagewoof_configs_pin_verified_external_commits():
    tiny = load_config("configs/tiny.yaml")
    assert tiny.text.model_name == "__tiny__"
    for path in (
        "configs/imagewoof_64.yaml",
        "configs/imagewoof_256.yaml",
        "configs/imagewoof_256_e2e_ibq.yaml",
        "configs/imagewoof_256_e2e_fsq.yaml",
    ):
        cfg = load_config(path)
        assert cfg.text.revision == MODEL_REVISION
        assert cfg.data.revision == DATASET_REVISION
        assert cfg.text.trust_remote_code is False


def test_cache_key_tracks_external_revisions():
    cfg = Config()
    cfg.run_name = "identity"
    cfg.text.cache_dir = "/tmp/imagegen-cache-key-test"
    cfg.text.revision = MODEL_REVISION
    cfg.data.revision = DATASET_REVISION
    baseline = caption_cache_path(cfg, train=True)

    cfg.text.revision = "0" * 40
    assert caption_cache_path(cfg, train=True) != baseline
    cfg.text.revision = MODEL_REVISION
    cfg.data.revision = "1" * 40
    assert caption_cache_path(cfg, train=True) != baseline


def test_cache_loader_explicitly_uses_restricted_deserialization():
    payload = {
        "metadata": {},
        "captions": ["a dog"],
        "hidden": torch.zeros(1, 2, 3),
        "mask": torch.ones(1, 2, dtype=torch.bool),
    }
    with patch("imagegen.text.cache.torch.load", return_value=payload) as mocked:
        cache = load_caption_cache("cache.pt")
    assert len(cache) == 1
    assert mocked.call_args.kwargs["weights_only"] is True


def test_cache_payload_round_trips_under_restricted_loader():
    payload = {
        "metadata": {"version": 2, "text_revision": MODEL_REVISION},
        "captions": ["a dog", "another dog"],
        "hidden": torch.randn(2, 4, 8),
        "mask": torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.bool),
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cache.pt"
        torch.save(payload, path)
        cache = load_caption_cache(path)
    assert torch.equal(cache.hidden, payload["hidden"])
    assert torch.equal(cache.mask, payload["mask"])
    assert cache.captions == payload["captions"]


def test_cache_loader_rejects_malformed_payloads():
    valid = {
        "metadata": {"version": 2},
        "captions": ["a dog"],
        "hidden": torch.zeros(1, 2, 3),
        "mask": torch.ones(1, 2, dtype=torch.bool),
    }
    malformed = [
        [],
        {key: value for key, value in valid.items() if key != "metadata"},
        {**valid, "metadata": []},
        {**valid, "captions": "a dog"},
        {**valid, "hidden": torch.zeros(1, 2, 3, dtype=torch.long)},
        {**valid, "hidden": torch.zeros(2, 3)},
        {**valid, "mask": torch.ones(1, 3, dtype=torch.bool)},
        {**valid, "mask": torch.ones(1, 2, dtype=torch.long)},
        {**valid, "captions": []},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for index, payload in enumerate(malformed):
            path = Path(tmp) / f"invalid-{index}.pt"
            torch.save(payload, path)
            try:
                load_caption_cache(path)
            except ValueError as exc:
                assert "Invalid text cache" in str(exc)
            else:
                raise AssertionError(f"malformed payload {index} should be rejected")


def test_cache_loader_rejects_encoder_commit_mismatch():
    payload = {
        "metadata": {
            "version": 2,
            "text_revision": MODEL_REVISION,
            "encoder_commit": "0" * 40,
        },
        "captions": ["a dog"],
        "hidden": torch.zeros(1, 2, 3),
        "mask": torch.ones(1, 2, dtype=torch.bool),
    }
    expected = {"version": 2, "text_revision": MODEL_REVISION}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cache.pt"
        torch.save(payload, path)
        try:
            load_caption_cache(path, expected)
        except ValueError as exc:
            assert "encoder commit" in str(exc)
            assert "rebuild" in str(exc).lower()
        else:
            raise AssertionError("cache produced by a different encoder commit should be rejected")


def test_text_encoder_common_path_does_not_request_all_hidden_layers():
    class RecordingEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls: list[dict] = []

        def forward(self, input_ids, **kwargs):
            self.calls.append(kwargs)
            hidden = torch.zeros(*input_ids.shape, 8)
            return SimpleNamespace(last_hidden_state=hidden)

    cfg = Config().text
    cfg.model_name = "__tiny__"
    cfg.max_length = 4
    conditioner = TextConditioner(cfg, out_dim=8)
    encoder = RecordingEncoder()
    conditioner.encoder = encoder  # pyrefly: ignore[bad-assignment]  # test double

    encoded = conditioner.encode(["dog"], torch.device("cpu"))
    assert encoded.hidden.shape == (1, 4, 8)
    assert len(encoder.calls) == 1
    assert "output_hidden_states" not in encoder.calls[0]


def test_text_encoder_hidden_layer_fallback_is_deliberate():
    class FallbackEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls: list[dict] = []

        def forward(self, input_ids, **kwargs):
            self.calls.append(kwargs)
            if kwargs.get("output_hidden_states"):
                hidden = torch.zeros(*input_ids.shape, 8)
                return SimpleNamespace(hidden_states=(hidden,))
            return SimpleNamespace()

    cfg = Config().text
    cfg.model_name = "__tiny__"
    cfg.max_length = 4
    conditioner = TextConditioner(cfg, out_dim=8)
    encoder = FallbackEncoder()
    conditioner.encoder = encoder  # pyrefly: ignore[bad-assignment]  # test double

    encoded = conditioner.encode(["dog"], torch.device("cpu"))
    assert encoded.hidden.shape == (1, 4, 8)
    assert len(encoder.calls) == 2
    assert "output_hidden_states" not in encoder.calls[0]
    assert encoder.calls[1]["output_hidden_states"] is True


def test_vfm_loads_code_from_a_pinned_dinov2_commit():
    class FakeVFM(torch.nn.Module):
        patch_size = 14
        embed_dim = 8

    assert DINOV2_REPO_REF == f"facebookresearch/dinov2:{DINOV2_REVISION}"
    with patch("imagegen.objectives.vfm.torch.hub.load", return_value=FakeVFM()) as mocked:
        VFMAligner("dinov2_vitl14", 4, 4, 2)
    mocked.assert_called_once_with(DINOV2_REPO_REF, "dinov2_vitl14")


if __name__ == "__main__":
    test_data_and_text_sizes_must_be_usable()
    test_model_dimensions_must_be_positive_and_compatible()
    test_quantizer_and_probability_values_must_be_valid()
    test_training_and_vfm_values_must_be_valid()
    test_cache_configs_require_immutable_revisions()
    test_imagewoof_configs_pin_verified_external_commits()
    test_cache_key_tracks_external_revisions()
    test_cache_loader_explicitly_uses_restricted_deserialization()
    test_cache_payload_round_trips_under_restricted_loader()
    test_cache_loader_rejects_malformed_payloads()
    test_cache_loader_rejects_encoder_commit_mismatch()
    test_text_encoder_common_path_does_not_request_all_hidden_layers()
    test_text_encoder_hidden_layer_fallback_is_deliberate()
    test_vfm_loads_code_from_a_pinned_dinov2_commit()
    print("external artifact tests passed")
