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
