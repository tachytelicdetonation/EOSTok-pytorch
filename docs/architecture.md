# ImageGen Architecture

ImageGen combines an EOSTok-style end-to-end image-token training loop with
frozen Qwen prefix conditioning for caption-conditioned autoregressive image
generation.

The image path is:

```text
image -> encoder -> IBQ codes -> decoder
```

The AR path is:

```text
caption -> frozen Qwen -> projection -> text prefix
text prefix, <img>, previous image codes -> next image code
```

During training, the model optimizes reconstruction, next-token prediction, and
APR decoded-pixel losses. VFM alignment and GAN/adversary objectives are
implemented under `imagegen/objectives/`; the smoke-friendly 64px config
disables them, while the 256px recipe enables VFM, LPIPS, and GAN losses.

`ImageGenCriterion` and `Adversary` are siblings with separate optimizer
ownership. The training loop asks the adversary for the generator-side GAN
tensor and passes it to the criterion, while discriminator updates stay inside
the adversary boundary. The criterion does not retain an adversary module.

## Stable and Experimental Paths

The supported path is caption-conditioned image generation: the frozen text
encoder supplies a prefix, and the autoregressive output vocabulary contains
image codes.

`imagegen/models/unified.py` is a separate Stage-1 research prototype. It proves
that a tiny AR trunk can use a shared text/image vocabulary, interleaved streams,
and one next-token loss. It is not a production backbone and is not integrated
with the train/sample CLIs, data pipeline, checkpoints, or Qwen.
