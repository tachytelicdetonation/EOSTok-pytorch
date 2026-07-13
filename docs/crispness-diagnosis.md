# Crispness diagnosis

Date: 2026-07-10

## Verdict

The Imagewoof dataset is not the cause of the soft images. The primary failure is
the visual-tokenizer path: this repository combines a much smaller and much less
trained EOSTok-style 1D tokenizer with an IBQ bottleneck that collapses in hard
assignments. The previous codebook metric hid that collapse by reporting entropy
of the nearly uniform *soft* assignment probabilities rather than the hard codes
that the AR model actually consumes.

The project will remain end to end: the visual tokenizer, quantizer, decoder,
and caption-conditioned AR model will be optimized together. A frozen proven
tokenizer is retained only as a diagnostic ceiling that separates dataset
problems from trainable-tokenizer problems.

## Decisive controls

All tokenizer-only probes use deterministic, augmentation-free Imagewoof
subsets. `edge ratio` and `Laplacian ratio` compare reconstruction high-frequency
energy with the source image; 1.0 means the source detail level is preserved.

| Probe | Subset / steps | PSNR | Edge ratio | Laplacian ratio | Finding |
|---|---:|---:|---:|---:|---|
| Official LlamaGen VQ-16 | 256 / no training | 21.81 | 1.01 | 0.99 | Dataset and discrete reconstruction are healthy |
| Current 1D tokenizer, continuous | 128 / 3,000 | 20.58 | 0.57 | 0.28 | Learns slowly, remains structurally smooth |
| Current 1D tokenizer + IBQ | 128 / 3,000 | 12.90 | 0.14 | 0.06 | Quantization destroys most learned detail |
| Continuous init -> trainable IBQ | 128 / 2,000 + 1,500 | 20.44 | 0.53 | 0.25 | Staging prevents the from-scratch collapse |
| Experimental FSQ control | 128 / 2,500 peak | 17.16 | 0.42 | 0.30 | Better than IBQ, still below continuous |
| Continuous, 128 latents | 16 / 1,000 | 21.08 | 0.63 | 0.49 | The path can memorize a tiny set |
| Continuous, 256 latents | 16 / 1,000 | 21.46 | 0.66 | 0.51 | More latents help only slightly |
| Continuous + edge-aware loss | 16 / 1,000 | 20.95 | 0.69 | 0.54 | Better detail, not a root-cause fix |
| Experimental spatial decoder | 16 / 1,000 | 15.94 | 0.56 | 0.63 | A small local decoder is not enough |

The matched 3,000-step IBQ-from-scratch run ended with about 15 effective hard codes and 7%
batch usage out of a 1,024-code vocabulary, while soft perplexity remained about
1,021. The old metric therefore looked nearly perfect during severe collapse.
After 2,000 continuous reconstruction updates, the same trainable IBQ path
reached about 64 effective codes, 16% usage, and 20.44 dB. IBQ is therefore not
intrinsically unusable here; introducing it before the representation is stable
is the immediate failure mode.

Historical W&B runs agree with the probe. The strongest completed run inspected
(`rdkinwsl`) ended near PSNR 10.51 and LPIPS 0.63. Runs removing GAN/LPIPS,
removing APR, disabling nested dropout, and increasing token count all remained
soft or collapsed. Nested dropout and the uploaded dataset format are not the
dominant causes.

## What the cited papers actually assume

| Paper | Relevant design | Mismatch with this repository |
|---|---|---|
| EOSTok | Joint 1D ViT + IBQ + AR with APR | 165M tokenizer, 12+12 blocks at width 768, L=256, K=4096, batch 256, about 2M updates, LPIPS + StyleGAN-T + VFM alignment, EMA 0.9999 |
| OmniGen-AR | Decoder-only AR over fixed visual codes | Uses a separately trained Cosmos image/video tokenizer; it is not evidence that a small jointly trained tokenizer will be sharp |
| ARM | Frozen SigLIP2 encoder, FSQ-65K, pixel DiT supervision, FLUX renderer | Tokenizer trained on 2.2B image-text pairs; visual quality is rendered by a large diffusion decoder |
| UniAR | Frozen multi-level SigLIP2/BSQ tokenizer followed by a frozen SD3.5 DiT decoder | Modular tokenizer -> decoder -> AR training, roughly 1T AR tokens; decoder/tokenizer are far larger |
| LINA | Continuous VAE tokens, masked autoregression, flow-matching head | Different continuous-token paradigm; its locality result supports adding 2D inductive bias but not this IBQ path |
| ViQ | Continuous pretraining -> constrained bottleneck -> FSQ, then fixed decoder | Explicitly avoids direct quantization from scratch; uses a 1.3B encoder, 64K codes, billions of tokens, and a separately trained decoder |

Only EOSTok directly supports this repository's joint 1D-tokenizer premise, and
the shipped model/training budget is not close to its demonstrated regime. The
other inspirations reinforce a useful training-order lesson: stabilize a strong
visual representation before asking autoregressive gradients to reshape it.

## Architecture decision: end-to-end EOSTok track

1. Keep the encoder, quantizer, decoder, and AR model jointly trainable. The
   frozen LlamaGen VQ-16 tokenizer is a control only.
2. Begin with a short reconstruction stabilization phase in continuous latent
   space, then introduce quantization and enable the joint NTP/APR objective.
   This preserves final end-to-end supervision while avoiding the direct
   continuous-to-discrete jump that ViQ identifies as destructive.
3. Use warm-started IBQ as the recommended paper-faithful path. Support FSQ as
   an end-to-end ablation: it is much healthier than IBQ from scratch, but the
   staged IBQ control ultimately reconstructs better.
4. Make L=256 and K>=4096 the 256px baseline. Increase the tokenizer toward
   width 768 with 12+12 blocks as memory permits, and restore the full
   reconstruction/APR/VFM/GAN objective, paper EMA, larger effective batch, and
   a substantially longer training horizon.
5. Decode validation ground-truth codes every run. Abort before expensive AR
   evaluation when reconstruction or hard-code health fails the preflight.

The important boundary is not frozen versus trainable captions; it is whether
the jointly trained visual representation is already capable of sharp decoding
and remains non-collapsed while AR gradients are introduced.

The practical configuration is `configs/imagewoof_256_e2e_ibq.yaml`. Its two
commands are:

```bash
python -m imagegen.experiments.crispness_probe \
  --parquet data/320px/train-00000-of-00001.parquet \
  --subset 100000 --image-size 256 --batch-size 4 --steps 5000 \
  --arch transformer --bottleneck continuous --loss l1-edge \
  --hidden-dim 512 --enc-layers 8 --dec-layers 8 --num-heads 8 \
  --patch-size 16 --num-latents 256 --latent-dim 64 \
  --checkpoint-out runs/e2e_ibq_reconstruction_init.pt \
  --out-dir runs/e2e_ibq_reconstruction_probe

python -m imagegen.cli.train \
  --config configs/imagewoof_256_e2e_ibq.yaml \
  --init-reconstruction-checkpoint runs/e2e_ibq_reconstruction_init.pt
```

The second command introduces IBQ and jointly updates every image component and
the AR model; the initialization is strict and none of those weights is frozen.

## Fast feedback loop

The loop is `imagegen.experiments.crispness_probe`:

1. Sixteen images, continuous bottleneck, 1,000 steps: verifies the encoder and
   decoder can overfit and retain edges.
2. Same seed with the candidate quantizer: measures the quantization penalty and
   hard code collapse.
3. 128 images, 3,000 steps: rejects tiny-set memorization tricks.
4. Frozen-tokenizer control: establishes the attainable reconstruction floor on
   the same images.
5. Only after these pass, run caption AR training and generation metrics.

Minimum preflight gates for 256px experiments:

- ground-truth-code PSNR >= 20 dB;
- edge ratio >= 0.80;
- hard perplexity and usage must not trend downward while soft perplexity stays
  high;
- visual inspection of a fixed original/reconstruction grid.

Training computes these diagnostics over the complete effective batch, including
all gradient-accumulation microbatches. Hard perplexity comes from combined
selected-code counts; soft perplexity comes from the combined assignment
distribution.

The current 1D tokenizer fails the edge gate even without quantization; IBQ fails
all three quantitative gates. LlamaGen VQ-16 passes them immediately.

## Implemented safeguards and artifacts

- `IBQQuantizer.perplexity` now measures hard selected codes.
- `soft_perplexity` is retained as a separate optimization diagnostic.
- Training logs expose both metrics.
- A regression test reproduces the old false-healthy signal.
- `crispness_probe.py` supports continuous, IBQ, experimental FSQ, edge-aware
  loss, alternative decoders, deterministic subsets, and reconstruction
  checkpoint handoff.
- `pretrained_tokenizer_probe.py` provides the frozen LlamaGen control.
  Every probe writes to a content-identified run directory and records the
  ImageGen commit, normalized configuration, and input identity. Existing run
  identities are never appended or overwritten implicitly.
- The pretrained control records the LlamaGen commit/dirty state plus SHA-256
  digests for its checkpoint and parquet input.
- `e2e_config_smoke.py` defines the CUDA full-objective verification path. Before
  this stabilization, the recommended 95.1M-parameter IBQ model was observed to
  complete a batch-4 forward/backward pass on RTX 4090 with LPIPS, DINOv2, and
  the adversarial objective at 4.69 GiB peak allocated memory. That historical
  measurement was not rerun on this non-CUDA workstation and is not evidence for
  the stabilized commit.
