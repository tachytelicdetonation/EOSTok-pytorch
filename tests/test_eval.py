from __future__ import annotations

from pathlib import Path

from imagegen.cli.eval import (
    _prepare_real_cache,
    _real_cache_identity,
    _write_real_cache_manifest,
)
from imagegen.config import Config


def _write_pngs(path: Path, count: int) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        (path / f"{index:06d}.png").write_bytes(b"png")


def test_real_cache_rejects_same_count_from_different_dataset_identity(
    tmp_path: Path,
):
    real_dir = tmp_path / "real_2"
    first = Config()
    first.data.hf_name = "example/first"
    first.data.revision = "1" * 40
    first_identity = _real_cache_identity(first, target=2)
    _write_pngs(real_dir, 2)
    _write_real_cache_manifest(real_dir, first_identity)
    assert _prepare_real_cache(real_dir, first_identity) is True

    second = Config()
    second.data.hf_name = "example/second"
    second.data.revision = "2" * 40
    second_identity = _real_cache_identity(second, target=2)
    assert _prepare_real_cache(real_dir, second_identity) is False
    assert not list(real_dir.glob("*.png"))
    assert not (real_dir / "manifest.json").exists()


def test_real_cache_rejects_incomplete_or_unmanifested_images(tmp_path: Path):
    real_dir = tmp_path / "real_2"
    identity = _real_cache_identity(Config(), target=2)

    _write_pngs(real_dir, 1)
    _write_real_cache_manifest(real_dir, identity)
    assert _prepare_real_cache(real_dir, identity) is False

    _write_pngs(real_dir, 2)
    assert _prepare_real_cache(real_dir, identity) is False
    assert not list(real_dir.glob("*.png"))
