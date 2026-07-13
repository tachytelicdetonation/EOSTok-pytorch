from __future__ import annotations
import argparse
import sys
from types import SimpleNamespace
from typing import cast

from pathlib import Path
import pytest
import torch
import torch.nn as nn

from imagegen.experiments import crispness_probe

from imagegen.experiments.provenance import (
    git_identity,
    normalized_hash,
    sha256_file,
)


def test_provenance_hashes_content_and_normalized_configuration(tmp_path: Path):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint bytes")

    assert sha256_file(checkpoint) == (
        "469f693d77e177ec6267a25a17f3d1c60a1156bbc63e63d23b2c02eb15d1a38c"
    )
    assert normalized_hash({"b": 2, "a": [1, 3]}) == normalized_hash(
        {"a": [1, 3], "b": 2}
    )
    assert normalized_hash({"a": 1}) != normalized_hash({"a": 2})


def test_git_identity_records_commit_and_dirty_state():
    root = Path(__file__).resolve().parents[1]
    identity = git_identity(root)

    assert len(str(identity["commit"])) == 40
    assert isinstance(identity["dirty"], bool)


def test_probe_run_identity_hashes_initialization_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    parquet = tmp_path / "images.parquet"
    parquet.write_bytes(b"dataset")
    checkpoint = tmp_path / "reconstruction.pt"
    checkpoint.write_bytes(b"first checkpoint")
    args = argparse.Namespace(
        fsq_levels=(4, 4),
        init_reconstruction_checkpoint=str(checkpoint),
        parquet=str(parquet),
        dataset="unused",
        dataset_config=None,
        dataset_revision=None,
        split="train",
    )
    dataset = cast(
        crispness_probe.FixedImageSubset,
        SimpleNamespace(indices=[3, 1]),
    )
    monkeypatch.setattr(
        crispness_probe,
        "git_identity",
        lambda _root: {"commit": "a" * 40, "dirty": False},
    )

    _, first_provenance, first_run_id, _ = crispness_probe.probe_run_identity(
        args, dataset
    )
    checkpoint.write_bytes(b"second checkpoint")
    _, second_provenance, second_run_id, _ = crispness_probe.probe_run_identity(
        args, dataset
    )

    assert first_run_id != second_run_id
    assert (
        first_provenance["init_reconstruction_checkpoint"]
        != second_provenance["init_reconstruction_checkpoint"]
    )


def test_incompatible_probe_checkpoint_creates_no_run_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    class Images(torch.utils.data.Dataset):
        indices = list(range(8))

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, index: int):
            return torch.zeros(3, 8, 8)

    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(1, 1)
            self.decoder = nn.Linear(1, 1)

    parquet = tmp_path / "images.parquet"
    parquet.write_bytes(b"dataset")
    checkpoint = tmp_path / "incompatible.pt"
    torch.save({"model": {"unrelated": torch.ones(1)}}, checkpoint)
    out_root = tmp_path / "runs"
    monkeypatch.setattr(crispness_probe, "build_dataset", lambda _args: Images())
    monkeypatch.setattr(crispness_probe, "TokenizerProbe", lambda _args: Probe())
    monkeypatch.setattr(
        crispness_probe,
        "git_identity",
        lambda _root: {"commit": "a" * 40, "dirty": False},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "crispness_probe",
            "--parquet",
            str(parquet),
            "--init-reconstruction-checkpoint",
            str(checkpoint),
            "--out-dir",
            str(out_root),
        ],
    )

    with pytest.raises(RuntimeError, match="Incompatible reconstruction checkpoint"):
        crispness_probe.main()

    assert not out_root.exists()
