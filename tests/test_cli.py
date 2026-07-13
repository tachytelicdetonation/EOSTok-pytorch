"""Command-line validation tests that must fail before loading any artifacts."""

from __future__ import annotations

import subprocess
import sys

import pytest


def _run_module(module: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("value", ["0", "-1"])
def test_sample_rejects_non_positive_num_before_loading_config(value: str):
    result = _run_module(
        "imagegen.cli.sample",
        "--config",
        "missing.yaml",
        "--ckpt",
        "missing.ckpt",
        "--num",
        value,
    )

    assert result.returncode == 2
    assert "argument --num: must be greater than 0" in result.stderr
    assert "FileNotFoundError" not in result.stderr


@pytest.mark.parametrize("value", ["0", "-1"])
def test_sample_rejects_non_positive_batch_size(value: str):
    result = _run_module(
        "imagegen.cli.sample",
        "--config",
        "missing.yaml",
        "--ckpt",
        "missing.ckpt",
        "--batch-size",
        value,
    )

    assert result.returncode == 2
    assert "argument --batch-size: must be greater than 0" in result.stderr
    assert "FileNotFoundError" not in result.stderr


@pytest.mark.parametrize("value", ["0", "-0.1", "nan", "inf"])
def test_sample_rejects_non_positive_temperature(value: str):
    result = _run_module(
        "imagegen.cli.sample",
        "--config",
        "missing.yaml",
        "--ckpt",
        "missing.ckpt",
        "--temperature",
        value,
    )

    assert result.returncode == 2
    assert "argument --temperature: must be greater than 0" in result.stderr
    assert "FileNotFoundError" not in result.stderr


def test_sample_rejects_negative_top_k():
    result = _run_module(
        "imagegen.cli.sample",
        "--config",
        "missing.yaml",
        "--ckpt",
        "missing.ckpt",
        "--top-k",
        "-1",
    )

    assert result.returncode == 2
    assert "argument --top-k: must be at least 0" in result.stderr
    assert "FileNotFoundError" not in result.stderr


@pytest.mark.parametrize("value", ["-0.1", "1.1", "nan", "inf"])
def test_sample_rejects_top_p_outside_unit_interval(value: str):
    result = _run_module(
        "imagegen.cli.sample",
        "--config",
        "missing.yaml",
        "--ckpt",
        "missing.ckpt",
        "--top-p",
        value,
    )

    assert result.returncode == 2
    assert "argument --top-p: must be between 0 and 1" in result.stderr
    assert "FileNotFoundError" not in result.stderr


@pytest.mark.parametrize("value", ["0", "-1"])
def test_eval_rejects_non_positive_sample_count(value: str):
    result = _run_module(
        "imagegen.cli.eval",
        "--config",
        "missing.yaml",
        "--ckpt",
        "missing.ckpt",
        "--mode",
        "recon",
        "--num",
        value,
    )

    assert result.returncode == 2
    assert "argument --num: must be greater than 0" in result.stderr
    assert "clean-fid not installed" not in result.stderr


@pytest.mark.parametrize("option", ["--max-steps", "--stop-after"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_train_rejects_non_positive_step_controls_before_loading_config(
    option: str,
    value: str,
):
    result = _run_module(
        "imagegen.cli.train",
        "--config",
        "missing.yaml",
        option,
        value,
    )

    assert result.returncode == 2
    assert f"argument {option}: must be greater than 0" in result.stderr
    assert "FileNotFoundError" not in result.stderr


@pytest.mark.parametrize("value", ["-0.1", "nan", "inf"])
def test_sample_rejects_invalid_cfg_before_loading_config(value: str):
    result = _run_module(
        "imagegen.cli.sample",
        "--config",
        "missing.yaml",
        "--ckpt",
        "missing.ckpt",
        "--cfg",
        value,
    )

    assert result.returncode == 2
    assert "argument --cfg: must be finite and at least 0" in result.stderr
    assert "FileNotFoundError" not in result.stderr


@pytest.mark.parametrize("value", ["-0.1", "nan", "inf"])
def test_eval_rejects_invalid_cfg_before_loading_artifacts(value: str):
    result = _run_module(
        "imagegen.cli.eval",
        "--config",
        "missing.yaml",
        "--ckpt",
        "missing.ckpt",
        "--mode",
        "gen",
        "--cfg",
        value,
    )

    assert result.returncode == 2
    assert "argument --cfg: must be finite and at least 0" in result.stderr
    assert "clean-fid not installed" not in result.stderr


def test_crispness_probe_rejects_subset_smaller_than_batch_before_loading_data():
    result = _run_module(
        "imagegen.experiments.crispness_probe",
        "--parquet",
        "missing.parquet",
        "--subset",
        "1",
        "--batch-size",
        "2",
    )

    assert result.returncode == 2
    assert "--subset must be at least --batch-size" in result.stderr
    assert "FileNotFoundError" not in result.stderr


def test_crispness_probe_requires_remote_dataset_revision():
    result = _run_module("imagegen.experiments.crispness_probe")

    assert result.returncode == 2
    assert "--dataset-revision is required without --parquet" in result.stderr


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--workers", "-1"),
        ("--steps", "0"),
        ("--temperature", "nan"),
        ("--commit-weight", "-0.1"),
    ],
)
def test_crispness_probe_rejects_invalid_controls(option: str, value: str):
    result = _run_module(
        "imagegen.experiments.crispness_probe",
        "--parquet",
        "missing.parquet",
        option,
        value,
    )

    assert result.returncode == 2
    assert f"argument {option}" in result.stderr
    assert "FileNotFoundError" not in result.stderr


def test_pretrained_probe_rejects_subset_smaller_than_batch_before_hashing():
    result = _run_module(
        "imagegen.experiments.pretrained_tokenizer_probe",
        "--parquet",
        "missing.parquet",
        "--llamagen-root",
        "missing",
        "--checkpoint",
        "missing.ckpt",
        "--subset",
        "1",
        "--batch-size",
        "2",
    )

    assert result.returncode == 2
    assert "--subset must be at least --batch-size" in result.stderr
    assert "FileNotFoundError" not in result.stderr


def test_e2e_smoke_rejects_invalid_dimensions_before_loading_config():
    result = _run_module(
        "imagegen.experiments.e2e_config_smoke",
        "--config",
        "missing.yaml",
        "--batch-size",
        "0",
    )

    assert result.returncode == 2
    assert "argument --batch-size: must be greater than 0" in result.stderr
    assert "FileNotFoundError" not in result.stderr


def test_train_rejects_resume_with_reconstruction_initialization():
    result = _run_module(
        "imagegen.cli.train",
        "--config",
        "missing.yaml",
        "--resume",
        "resume.ckpt",
        "--init-reconstruction-checkpoint",
        "reconstruction.ckpt",
    )

    assert result.returncode == 2
    assert "mutually exclusive" in result.stderr
    assert "FileNotFoundError" not in result.stderr


def test_sample_reads_prompts_file_before_loading_model_artifacts():
    result = _run_module(
        "imagegen.cli.sample",
        "--config",
        "missing.yaml",
        "--ckpt",
        "missing.ckpt",
        "--prompts-file",
        "missing-prompts.txt",
    )

    assert result.returncode == 1
    assert "missing-prompts.txt" in result.stderr
    assert "missing.yaml" not in result.stderr
    assert "missing.ckpt" not in result.stderr
