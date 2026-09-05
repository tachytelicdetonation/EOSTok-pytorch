# ImageGen

## Research status and results

This repository has evolved from an EOSTok implementation into ImageGen. The
supported path is caption-conditioned image generation; the unified text/image
stream remains an offline prototype.

The [crispness diagnosis](docs/crispness-diagnosis.md) documents a concrete failure:
soft codebook perplexity appeared healthy while hard token assignments collapsed.
Controlled tokenizer probes separated dataset quality, continuous reconstruction,
and quantization. On the documented 128-image probes, staged continuous-to-IBQ
training reached 20.44 dB PSNR, versus 12.90 dB for IBQ from scratch. These runs
used different training schedules; they are diagnostic evidence, not a matched
compute benchmark or a full-scale paper reproduction.

Start with the 64px quickstart below, then follow the diagnosis for the 256px
stabilization workflow. Architecture and verification entry points are listed below.

ImageGen is a caption-conditioned autoregressive image-generation research
project. It keeps an EOSTok-style end-to-end image-token training loop, but uses
a frozen Qwen text encoder as prefix conditioning for the AR image-token model.

The default target is 64x64 Imagewoof captions from
`tachytelicdetonation/imagewoof-gemma4-31b-captions-multires`.

## Architecture

| Component | Where |
|---|---|
| 1D ViT tokenizer with hybrid attention masks | `imagegen/models/tokenizer.py` |
| End-to-end IBQ and FSQ quantizers with soft-STE indices | `imagegen/models/quantizer.py` |
| Prefix-conditioned AR image-token model | `imagegen/models/ar.py` |
| Full ImageGen model and APR/NTP path | `imagegen/models/imagegen.py` |
| Frozen Qwen text-prefix conditioner | `imagegen/text/conditioner.py` |
| APR/NTP/reconstruction objective | `imagegen/objectives/criterion.py` |
| Optional VFM alignment | `imagegen/objectives/vfm.py` |
| Optional GAN/adversary loss | `imagegen/objectives/adversary.py` |
| Hugging Face image-caption data | `imagegen/data/loader.py` |
| Training loop, EMA, checkpoints, AMP/device helpers | `imagegen/training/` |
| Train, sample, eval entrypoints | `imagegen/cli/` |
| Experimental unified text/image stream | `imagegen/models/unified.py` |

The supported training and sampling path is the caption-conditioned image
model: text is a conditioning prefix and the AR model predicts image codes.
`UnifiedStream` is a separate, offline Stage-1 prototype for a shared text/image
vocabulary and interleaved next-token loss. It is not connected to the training
CLI, sampling CLI, dataset pipeline, checkpoints, or the live Qwen backbone.

## Caption Conditioning

Captions are encoded by a frozen pretrained text model, projected to the AR
width, and prepended to the visual-token stream:

```text
text tokens, <img>, previous image codes -> next image code
```

The unconditional branch for CFG is the same sequence with an empty caption.
By default the text encoder is `Qwen/Qwen3.5-0.8B`, `freeze: true`, and
`save_encoder_state: false`, so checkpoints do not duplicate frozen Qwen
weights.

For dataset training, frozen text-encoder outputs are cached once under
`data/text_cache/`. Training then constructs ImageGen without a live Qwen
encoder and feeds cached hidden states through the trainable `token_proj`
layer. The full text encoder is loaded only when building or rebuilding the
cache, or for live-prompt sampling where the user supplies new text at runtime.

## Default Config

The default config is `configs/imagewoof_64.yaml`.

- Imagewoof captions at 64x64
- frozen `Qwen/Qwen3.5-0.8B`
- prefix-token AR conditioning
- cached train/validation caption encoder outputs
- `vfm.enabled: false`
- `loss.gan: 0.0`
- `loss.lpips_enabled: false`

VFM alignment and GAN/adversary loss are disabled in the smoke-friendly 64px
path and enabled by `configs/imagewoof_256.yaml`. The shipped adversary is a
lightweight PatchGAN-style discriminator, not the paper's StyleGAN-T model.

## Crispness workflow

For 256px end-to-end training, use
`configs/imagewoof_256_e2e_ibq.yaml` and the staged initialization documented in
[`docs/crispness-diagnosis.md`](docs/crispness-diagnosis.md). The first stage
stabilizes the trainable encoder/decoder in continuous space. The second stage
introduces the discrete quantizer and jointly updates the encoder, quantizer,
decoder, caption AR model, and APR path; no image component is frozen.
`configs/imagewoof_256_e2e_fsq.yaml` is the matched end-to-end FSQ ablation.

Training logs report effective-batch `cb_ppl` from combined hard selected-code
counts and `cb_soft_ppl` from the combined soft assignment distribution across
all accumulation microbatches. A large soft value with low hard perplexity is a
collapse signal, not healthy codebook usage.

## Quickstart

```bash
uv sync --frozen

uv run --frozen python -m imagegen.cli.train \
  --config configs/imagewoof_64.yaml \
  --max-steps 300

uv run --frozen python -m imagegen.cli.sample \
  --config configs/imagewoof_64.yaml \
  --ckpt runs/imagewoof_64/last.ckpt \
  --prompt "a terrier dog standing outside" \
  --out imagewoof_prompt.png
```

Training downloads the selected Hugging Face split on first run.
With the default frozen encoder config, training also builds matching train and
validation caption caches before the model is moved into the main training path.
Use `--text-cache off` to keep the live encoder in memory, or
`--rebuild-text-cache` to force cache regeneration after changing text settings.

`--max-steps` defines the immutable learning-rate/checkpoint horizon. To pause a
run early while preserving exact resume semantics, start it with the final
`--max-steps` value and use `--stop-after N`; resume with the same configuration
and horizon. Checkpoints without persisted schedule metadata require the
explicit, inexact `--allow-inexact-resume` override.

## Verification

Run the same complete checks as CI from the repository root:

```bash
uv lock --check
uv sync --frozen
uv run --frozen pytest -q
uv run --frozen pyrefly check
git diff --check
```

The smoke and Stage-1 prototype suites also retain direct script entrypoints for
focused local runs:

```bash
uv run --frozen python tests/test_smoke.py
uv run --frozen python tests/test_multimodal.py
```

## Research References

This is a new ImageGen codebase. The main training recipe remains influenced by
EOSTok, and the text-prefix AR direction is informed by recent autoregressive
multimodal/image-generation work:

- [EOSTok](https://arxiv.org/abs/2605.00503)
- [OmniGen-AR](https://arxiv.org/abs/2606.09156)
- [ARM](https://arxiv.org/abs/2606.11188)
- [UniAR](https://arxiv.org/abs/2606.18249)
- [LINA](https://arxiv.org/abs/2601.22630)
- [ViQ](https://arxiv.org/abs/2606.27313)

## License

[MIT](LICENSE) for the code in this repository. Papers, pretrained models,
datasets, and trademarks remain the property of their respective owners.
