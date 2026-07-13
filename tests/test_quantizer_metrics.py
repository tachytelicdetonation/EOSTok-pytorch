import contextlib
from types import SimpleNamespace

import pytest
import torch

from imagegen.models.quantizer import (
    CodebookStatistics,
    FSQQuantizer,
    IBQQuantizer,
    codebook_metrics,
)
from imagegen.training.train_loop import (
    aggregate_training_metrics,
    effective_assignment_mean,
)


def test_perplexity_tracks_hard_assignments_not_uniform_softmax():
    quantizer = IBQQuantizer(codebook_size=32, latent_dim=4, temperature=1.0)
    identical_latents = torch.ones(2, 8, 4)

    output = quantizer(identical_latents)

    assert output["perplexity"].item() == pytest.approx(1.0)
    assert output["usage"].item() == pytest.approx(1 / 32)
    assert output["soft_perplexity"].item() > output["perplexity"].item()


def test_fsq_preserves_end_to_end_gradients_and_hard_code_decoding():
    quantizer = FSQQuantizer(latent_dim=8, levels=(4, 4, 4), temperature=0.25)
    latents = torch.randn(2, 5, 8, requires_grad=True)

    output = quantizer(latents)

    assert output["ind"].shape == (2, 5, 64)
    assert output["indices"].shape == (2, 5)
    assert torch.allclose(
        output["z_q"],
        quantizer.codes_to_latents(output["indices"]),
        atol=1e-6,
    )
    assert 1 <= output["perplexity"].item() <= 10
    assert 0 < output["usage"].item() <= 10 / 64

    weights = torch.linspace(-1, 1, 64)
    loss = output["z_q"].square().mean() + (output["ind"] * weights).mean()
    loss.backward()

    assert latents.grad is not None and latents.grad.abs().sum() > 0
    assert quantizer.project_in.weight.grad is not None
    assert quantizer.project_in.weight.grad.abs().sum() > 0
    assert quantizer.project_out.weight.grad is not None
    assert quantizer.project_out.weight.grad.abs().sum() > 0


def test_effective_batch_metrics_combine_counts_and_weight_unequal_batches():
    first = CodebookStatistics(
        hard_counts=torch.tensor([2.0, 0.0]),
        soft_sum=torch.tensor([1.5, 0.5]),
        token_count=2,
    )
    second = CodebookStatistics(
        hard_counts=torch.tensor([0.0, 6.0]),
        soft_sum=torch.tensor([1.5, 4.5]),
        token_count=6,
    )
    entries = [
        (
            1,
            2,
            {
                "loss": torch.tensor(1.0),
                "ar_acc": torch.tensor(0.25),
                "cb_ppl": torch.tensor(-1.0),
                "cb_soft_ppl": torch.tensor(-1.0),
                "cb_use": torch.tensor(-1.0),
            },
            first,
        ),
        (
            3,
            4,
            {
                "loss": torch.tensor(3.0),
                "ar_acc": torch.tensor(0.75),
                "cb_ppl": torch.tensor(-2.0),
                "cb_soft_ppl": torch.tensor(-2.0),
                "cb_use": torch.tensor(-2.0),
            },
            second,
        ),
    ]

    metrics, mean_keep_tokens = aggregate_training_metrics(entries)
    expected = codebook_metrics(
        CodebookStatistics(
            hard_counts=torch.tensor([2.0, 6.0]),
            soft_sum=torch.tensor([3.0, 5.0]),
            token_count=8,
        )
    )

    assert metrics["loss"].item() == pytest.approx(2.5)
    assert metrics["ar_acc"].item() == pytest.approx(0.625)
    assert torch.equal(metrics["cb_ppl"], expected[0])
    assert torch.equal(metrics["cb_soft_ppl"], expected[1])
    assert torch.equal(metrics["cb_use"], expected[2])
    assert mean_keep_tokens == pytest.approx(3.5)


def test_fsq_skips_the_effective_assignment_prepass():
    class CountingModel:
        def __init__(self, requires_statistics: bool):
            self.quantizer = SimpleNamespace(
                requires_effective_batch_statistics=requires_statistics
            )
            self.calls = 0

        def assignment_statistics(self, image):
            self.calls += 1
            return image.sum(0), image.shape[0]

    images = [torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 4.0]])]
    fsq_model = CountingModel(requires_statistics=False)
    assert (
        effective_assignment_mean(
            model=fsq_model,
            images=images,
            codebook_size=2,
            device=torch.device("cpu"),
            amp_ctx=contextlib.nullcontext,
        )
        is None
    )
    assert fsq_model.calls == 0

    ibq_model = CountingModel(requires_statistics=True)
    mean = effective_assignment_mean(
        model=ibq_model,
        images=images,
        codebook_size=2,
        device=torch.device("cpu"),
        amp_ctx=contextlib.nullcontext,
    )
    assert mean is not None
    assert ibq_model.calls == len(images)
    assert torch.equal(mean, torch.tensor([2.0, 3.0]))
