"""Index Backpropagation Quantization (IBQ) as used by EOSTok (Eq. 1 / Eq. 7).

logits = [z^T C_1, ..., z^T C_K] with both z and the codebook l2-normalized,
p = softmax(logits / tau), and the straight-through one-hot index

    Ind = onehot(argmax p) + p - stopgrad(p)

so that the gradient of any downstream loss reaches *all* codebook entries and
the encoder. z_q = Ind^T C is the quantized latent; Ind is also used to softly
embed tokens into the AR model (h = Ind^T Embed).

Regularizers: commitment loss + entropy loss (per-sample entropy down, batch
average entropy up) to keep codebook usage high.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class CodebookStatistics:
    """Detached sufficient statistics for effective-batch diagnostics."""

    hard_counts: torch.Tensor
    soft_sum: torch.Tensor
    token_count: int


def codebook_metrics(
    statistics: CodebookStatistics,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if statistics.token_count <= 0:
        raise ValueError("Codebook statistics token_count must be positive")
    hard_total = statistics.hard_counts.sum()
    if not bool(hard_total > 0):
        raise ValueError("Codebook hard counts must contain at least one token")
    hard_probability = statistics.hard_counts / hard_total
    active_probability = hard_probability[hard_probability > 0]
    hard_perplexity = (
        -(active_probability * active_probability.log()).sum()
    ).exp()
    usage = (statistics.hard_counts > 0).float().mean()

    soft_mean = statistics.soft_sum / statistics.token_count
    soft_entropy = -(soft_mean * (soft_mean + 1e-8).log()).sum()
    return hard_perplexity, soft_entropy.exp(), usage


class IBQQuantizer(nn.Module):
    requires_effective_batch_statistics = True

    def __init__(self, codebook_size: int, latent_dim: int, temperature: float = 1.0):
        super().__init__()
        self.codebook_size = codebook_size
        self.temperature = temperature
        self.codebook = nn.Parameter(torch.randn(codebook_size, latent_dim) * 0.02)

    def _assignment_probabilities(self, z: torch.Tensor) -> torch.Tensor:
        z_n = F.normalize(z.float(), dim=-1)
        c_n = F.normalize(self.codebook.float(), dim=-1)
        logits = torch.einsum("bld,kd->blk", z_n, c_n) / self.temperature
        return logits.softmax(dim=-1)

    @torch.no_grad()
    def assignment_statistics(self, z: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Return sufficient statistics for effective-batch code usage.

        The probability sum and token count let callers combine unequal
        micro-batches without retaining any forward graph.
        """
        with torch.autocast(z.device.type, enabled=False):
            p = self._assignment_probabilities(z)
            flat = p.reshape(-1, self.codebook_size)
            return flat.sum(0), flat.shape[0]

    def forward(
        self,
        z: torch.Tensor,
        batch_assignment_mean: torch.Tensor | None = None,
    ):
        """z: (B, L, d). Returns dict with z_q, soft one-hot ind, indices, reg
        losses, and codebook-health diagnostics (perplexity, usage)."""
        out_dtype = z.dtype
        # Code assignment + entropy math stays fp32: under bf16 autocast the
        # softmax/argmax over K codes and the entropy reductions (small
        # differences of ~log K terms) lose precision, quietly weakening our
        # only codebook-collapse mitigation. No-op off cuda (no autocast there).
        with torch.autocast(z.device.type, enabled=False):
            z_n = F.normalize(z.float(), dim=-1)
            c_n = F.normalize(self.codebook.float(), dim=-1)

            logits = torch.einsum("bld,kd->blk", z_n, c_n) / self.temperature
            ind, p, indices = self.straight_through_onehot(logits)
            z_q = torch.einsum("blk,kd->bld", ind, c_n)

            commit_loss = F.mse_loss(z_n, z_q.detach()) + 0.25 * F.mse_loss(z_n.detach(), z_q)

            # Entropy regularization (MAGVIT-v2 style): confident per-token
            # assignments, uniform usage across the batch.
            eps = 1e-8
            flat = p.reshape(-1, self.codebook_size)
            per_sample_entropy = -(flat * (flat + eps).log()).sum(-1).mean()
            avg_p = flat.mean(0)
            if batch_assignment_mean is None:
                entropy_mean = avg_p
                negative_codebook_entropy = (
                    entropy_mean * (entropy_mean + eps).log()
                ).sum()
            else:
                if batch_assignment_mean.shape != (self.codebook_size,):
                    raise ValueError(
                        "batch_assignment_mean must have shape "
                        f"({self.codebook_size},), got {tuple(batch_assignment_mean.shape)}"
                    )
                # Linearize -H(mean(p)) at the detached effective-batch mean.
                # Its value and first derivative exactly match one full-batch
                # reduction, while each micro-batch can release its graph after
                # backward. Weight micro losses by their token counts.
                entropy_mean = batch_assignment_mean.detach().to(avg_p)
                negative_codebook_entropy = (
                    entropy_mean * (entropy_mean + eps).log()
                ).sum()
                slope = (entropy_mean + eps).log() + entropy_mean / (
                    entropy_mean + eps
                )
                negative_codebook_entropy = negative_codebook_entropy + (
                    slope * (avg_p - entropy_mean)
                ).sum()
            entropy_loss = per_sample_entropy + negative_codebook_entropy

            # Collapse alarms (no grad). ``perplexity`` must describe the hard
            # assignments that the AR model actually sees.  The entropy of the
            # soft assignment distribution is useful for optimization
            # diagnostics, but can remain almost uniform even when argmax has
            # collapsed to a tiny set of codes, so expose it separately.
            with torch.no_grad():
                hard_counts = torch.bincount(
                    indices.reshape(-1), minlength=self.codebook_size
                ).float()
                statistics = CodebookStatistics(
                    hard_counts=hard_counts,
                    soft_sum=flat.sum(0),
                    token_count=flat.shape[0],
                )
                perplexity, soft_perplexity, usage = codebook_metrics(statistics)

        return {
            "z_q": z_q.to(out_dtype),
            "ind": ind.to(out_dtype),
            "indices": indices,
            "commit_loss": commit_loss,
            "entropy_loss": entropy_loss,
            "perplexity": perplexity,
            "soft_perplexity": soft_perplexity,
            "usage": usage,
            "statistics": statistics,
        }

    def straight_through_onehot(self, logits: torch.Tensor):
        """Straight-through soft one-hot (Eq. 7) from logits (B, L, K):

            ind = onehot(argmax) + p - stopgrad(p)

        Gradients flow only through the softmax branch. Returns (ind, p, indices)
        so the entropy regularizer and the dict can reuse p/indices. This is the
        single home for the STE formulation, shared by the encoder-quantization
        path (forward) and the AR/APR path (ImageGen.forward)."""
        p = logits.softmax(dim=-1)
        indices = logits.argmax(dim=-1)
        hard = F.one_hot(indices, self.codebook_size).to(p.dtype)
        ind = hard + p - p.detach()
        return ind, p, indices

    @torch.no_grad()
    def codes_to_latents(self, indices: torch.Tensor) -> torch.Tensor:
        """Map hard code indices (B, L) to quantized latents (B, L, d) for sampling."""
        c_n = F.normalize(self.codebook, dim=-1)
        return c_n[indices]

    def soft_codes_to_latents(self, soft_ind: torch.Tensor) -> torch.Tensor:
        """Map (soft) one-hot indices (B, L, K) to latents, keeping gradients (APR path)."""
        c_n = F.normalize(self.codebook, dim=-1)
        return torch.einsum("blk,kd->bld", soft_ind, c_n)


class FSQQuantizer(nn.Module):
    """Finite Scalar Quantization with a soft-STE bridge to the AR model.

    FSQ has no learned embedding table. Trainable projections map the tokenizer
    latent to a handful of independently quantized scalar dimensions and back.
    For joint NTP/APR training we enumerate the small Cartesian vocabulary and
    use a factorized soft assignment behind the hard code, preserving the same
    end-to-end gradient seam as :class:`IBQQuantizer`.
    """
    requires_effective_batch_statistics = False

    def __init__(
        self,
        latent_dim: int,
        levels: tuple[int, ...],
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if not levels or any(level < 2 for level in levels):
            raise ValueError("FSQ levels must contain integers >= 2")
        self.levels = levels
        self.codebook_size = math.prod(levels)
        self.temperature = temperature
        self.project_in = nn.Linear(latent_dim, len(levels))
        self.project_out = nn.Linear(len(levels), latent_dim)

        level_tensor = torch.tensor(levels, dtype=torch.long)
        strides = torch.cumprod(
            torch.cat([torch.ones(1, dtype=torch.long), level_tensor[:-1]]),
            dim=0,
        )
        all_indices = torch.arange(self.codebook_size).unsqueeze(1)
        digits = (all_indices // strides) % level_tensor
        code_values = torch.stack(
            [
                torch.linspace(-1, 1, level)[digits[:, dim]]
                for dim, level in enumerate(levels)
            ],
            dim=-1,
        )
        self.level_tensor: torch.Tensor
        self.strides: torch.Tensor
        self.code_values: torch.Tensor
        self.register_buffer("level_tensor", level_tensor, persistent=False)
        self.register_buffer("strides", strides, persistent=False)
        self.register_buffer("code_values", code_values, persistent=False)

    def _continuous_and_probabilities(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        continuous = torch.tanh(self.project_in(z.float()))
        probabilities: torch.Tensor | None = None
        # Reverse order so dimension zero is the least-significant code digit,
        # matching ``strides`` and the enumerated ``code_values`` table.
        for dim in reversed(range(len(self.levels))):
            values = torch.linspace(
                -1,
                1,
                self.levels[dim],
                device=z.device,
                dtype=continuous.dtype,
            )
            logits = -(
                continuous[..., dim, None] - values
            ).square() / self.temperature
            scalar_probability = logits.softmax(dim=-1)
            if probabilities is None:
                probabilities = scalar_probability
            else:
                probabilities = (
                    probabilities.unsqueeze(-1)
                    * scalar_probability.unsqueeze(-2)
                ).flatten(-2)
        assert probabilities is not None
        return continuous, probabilities

    @torch.no_grad()
    def assignment_statistics(self, z: torch.Tensor) -> tuple[torch.Tensor, int]:
        with torch.autocast(z.device.type, enabled=False):
            _, probability = self._continuous_and_probabilities(z)
            flat = probability.reshape(-1, self.codebook_size)
            return flat.sum(0), flat.shape[0]

    def forward(
        self,
        z: torch.Tensor,
        batch_assignment_mean: torch.Tensor | None = None,
    ):
        del batch_assignment_mean  # FSQ does not optimize a batch entropy term.
        out_dtype = z.dtype
        with torch.autocast(z.device.type, enabled=False):
            continuous, probability = self._continuous_and_probabilities(z)
            levels = self.level_tensor.to(device=z.device, dtype=continuous.dtype)
            scaled = (continuous + 1) * (levels - 1) / 2
            digits = scaled.round().clamp_min(0)
            digits = torch.minimum(digits, levels - 1).long()
            indices = (digits * self.strides).sum(dim=-1)
            hard = F.one_hot(indices, self.codebook_size).to(probability.dtype)
            ind = hard + probability - probability.detach()

            code_latents = self.project_out(self.code_values.to(z.device))
            z_q = torch.einsum("blk,kd->bld", ind, code_latents)
            zero = z.new_zeros(())

            with torch.no_grad():
                flat_probability = probability.reshape(-1, self.codebook_size)
                statistics = CodebookStatistics(
                    hard_counts=torch.bincount(
                        indices.reshape(-1), minlength=self.codebook_size
                    ).float(),
                    soft_sum=flat_probability.sum(0),
                    token_count=flat_probability.shape[0],
                )
                perplexity, soft_perplexity, usage = codebook_metrics(statistics)

        return {
            "z_q": z_q.to(out_dtype),
            "ind": ind.to(out_dtype),
            "indices": indices,
            "commit_loss": zero,
            "entropy_loss": zero,
            "perplexity": perplexity,
            "soft_perplexity": soft_perplexity,
            "usage": usage,
            "statistics": statistics,
        }

    def straight_through_onehot(self, logits: torch.Tensor):
        p = logits.softmax(dim=-1)
        indices = logits.argmax(dim=-1)
        hard = F.one_hot(indices, self.codebook_size).to(p.dtype)
        return hard + p - p.detach(), p, indices

    def _code_latents(self) -> torch.Tensor:
        return self.project_out(self.code_values.to(self.project_out.weight.device))

    def codes_to_latents(self, indices: torch.Tensor) -> torch.Tensor:
        return self._code_latents()[indices]

    def soft_codes_to_latents(self, soft_ind: torch.Tensor) -> torch.Tensor:
        return torch.einsum("blk,kd->bld", soft_ind, self._code_latents())
