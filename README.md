# CrisperWhisper 2 MLX

CrisperWhisper 2.0 running locally on Apple Silicon with MLX.

This port was built with [MLX Porter](https://github.com/Amal-David/mlx-porting-skill),
the open-source MLX porting toolkit from
[Amal David](https://github.com/Amal-David). It handled the model inspection,
port plan, weight accounting, and parity workflow. The CrisperWhisper-specific
code lives here; the reusable porting tools live in MLX Porter. Its docs are at
[mlx-porter.pages.dev](https://mlx-porter.pages.dev/).

## What works

Version 0.2 includes:

- `verbatim` and `intended` transcription
- long audio through overlapping continuation chunks
- hotword prompts
- Verbatimize
- repetition repair and guarded early-EOT recovery
- cross-attention word timestamps
- opt-in strict speculative verification

These paths are implemented. Source parity and quality checks are still in
progress, so a few things deserve an honest caveat:

- The standard `CrisperWhisper2.0_small` checkpoint was not trained for hotword
  boosting. You can pass hotwords for API compatibility, but we are not claiming
  they improve accuracy on this checkpoint.
- Strict speculative decoding checks correctness first. Same-model drafting
  proves exactness, not speed. No faster draft has been validated for the small
  checkpoint.
- Temperature-coverage fallback remains unsupported. Passing
  `temperature_fallback=True` raises `NotImplementedError`.
- Early-EOT recovery is on by default for long-form, non-speculative decoding.
  It retries only when the word-placement and speech-tail checks suggest a
  low-confidence early stop. With strict speculation it is skipped with a
  warning.
- Verbatimize works on one 30-second window. Longer audio is truncated with a
  warning.

The full checklist, including what has and has not been proven yet, is in
[docs/PORT_PLAN.md](docs/PORT_PLAN.md).

## Install

You need Python 3.10+ and an Apple Silicon Mac for MLX inference.

```bash
python -m pip install .
```

For local development and the offline tests:

```bash
python -m pip install -e '.[dev]'
```

If you are doing source-oracle or parity work, install the eval extras too.
They pull in PyTorch and Transformers, so the normal install leaves them out:

```bash
python -m pip install -e '.[eval]'
```

The runtime version we tested is `mlx>=0.32,<0.33` with `mlx-audio==0.4.6`.

## Get or convert the model

The ready-to-use FP16 conversion is in the gated
[`amal-david/CrisperWhisper2.0_small-MLX`](https://huggingface.co/amal-david/CrisperWhisper2.0_small-MLX)
repo. You will need to accept the original non-commercial research license
before downloading it.

To convert the checkpoint yourself, first get access to
`nyralabs/CrisperWhisper2.0_small`, accept its license, and download revision
`dbb990d5817659bfe2033835fb6e696ee18ebca0`. Then run:

```bash
crisperwhisper-mlx-convert /path/to/upstream-snapshot ./crisperwhisper-small-mlx
```

The converter is strict on purpose. It accepts only the pinned source weight
hash and a new or empty output directory. It writes `model.safetensors`, copies
the complete tokenizer, processor, configuration, and license metadata, adds
`NOTICE`, and records every tensor in `WEIGHT_MAP.json` along with source hashes
and dtype details.

The converted weights and copied upstream files are not covered by this repo's
MIT license. See [Licensing](#licensing) below.

## Use it

Basic transcription:

```bash
crisperwhisper-mlx sample.wav \
  --model ./crisperwhisper-small-mlx \
  --mode verbatim \
  --language en
```

Use `--mode intended` for a cleaned transcript. Audio longer than 30 seconds
automatically switches to overlapping continuation chunks. The defaults are a
30-second window, 26-second stride, 12 context words, and up to two overlap
words held back from each non-final chunk:

```bash
crisperwhisper-mlx interview.wav \
  --model ./crisperwhisper-small-mlx \
  --chunk-duration 30 --stride 26 --context-words 12 --drop-words 2
```

Hotwords can be repeated. Just keep the small-checkpoint limitation above in
mind:

```bash
crisperwhisper-mlx meeting.wav \
  --model ./crisperwhisper-small-mlx \
  --hotword CrisperWhisper --hotword MLX
```

Verbatimize conditions a verbatim transcript on a supplied intended transcript:

```bash
crisperwhisper-mlx clip.wav \
  --model ./crisperwhisper-small-mlx \
  --verbatimize 'The cleaned transcript to condition on.'
```

Repetition repair is on by default. Turn it off with
`--no-hallucination-mitigation`. Add `--word-timestamps` for word timing. If a
converted checkpoint does not include `alignment_heads`, pass one or more
`--alignment-head LAYER:HEAD` values.

Results are printed as JSON, with chunk and word details when requested. The
timestamp path matches CrisperWhisper's full padded-window alignment, so a last
word can land a few tens of milliseconds past the nominal clip duration. We do
not silently clamp it because that would change source behavior.

Strict speculation is opt-in:

```bash
crisperwhisper-mlx sample.wav \
  --model ./crisperwhisper-small-mlx \
  --draft-model /path/to/compatible-draft \
  --speculative --speculative-k auto
```

Every proposal is checked token by token against target-greedy decoding. A
configured draft model does nothing until you also pass `--speculative`.

## Python API

```python
from crisperwhisper_mlx import CrisperWhisperMLX

model = CrisperWhisperMLX("./crisperwhisper-small-mlx")

result = model.transcribe(
    "interview.wav",
    mode="verbatim",
    hotwords=["CrisperWhisper", "MLX"],
    word_timestamps=True,
    hallucination_mitigation=True,
    early_eot_recovery=True,
)
print(result.text)
for word in result.words or []:
    print(word.word, word.start, word.end)

recovered = model.verbatimize(
    "clip.wav",
    "The cleaned transcript to condition on.",
    word_timestamps=True,
)
```

Long audio uses continuation automatically. For the correctness-first verifier,
construct the class with a compatible `draft_model` and pass
`speculative_decoding="strict"` to `transcribe`. A same-model draft is an
exactness check only; we are not making a speed claim for it.

NumPy mono waveforms work too. Pass the real sample rate through `sr`; the
library resamples to 16 kHz with SoXR.

## Built with MLX Porter

[MLX Porter](https://github.com/Amal-David/mlx-porting-skill) handled the boring
but important stuff: model inspection, the ASR/encoder-decoder route, tensor
accounting, pinned-source checks, and the staged parity plan.

The conversion gate requires every source tensor to be mapped or explicitly
explained in `WEIGHT_MAP.json`, with both source and converted files hashed. The
parity gates compare source-oracle features, encoder states, decoder logits,
greedy tokens, mode behavior, long-form seams, word boundaries, quality, and
performance under matched conditions. The exact commands and evidence checklist
are in [docs/PORT_PLAN.md](docs/PORT_PLAN.md).

Generated oracles, transcripts, reports, converted weights, and eval results
stay out of Git. Only aggregate evidence allowed by the upstream license should
be published. We do not call a parity, quality, or speed gate passed until there
is a real recorded result behind it.

## Licensing

The code written for this repo is MIT-licensed under [LICENSE](LICENSE).
CrisperWhisper weights, converted weights, configuration/tokenizer/processor
files, and model Outputs keep the
[nyra health Non-Commercial Research License](https://huggingface.co/nyralabs/CrisperWhisper2.0_small/blob/dbb990d5817659bfe2033835fb6e696ee18ebca0/LICENSE.md).
They cannot be used commercially or in production without a separate license
from Nyra.

Any Hugging Face repo containing the original or converted weights needs to
stay gated, include the complete upstream `LICENSE.md`, and include an exact,
unchanged copy of [NOTICE](NOTICE). The MIT license does not relicense the
weights, copied model files, or Outputs.

This is an independent project and is not affiliated with or endorsed by nyra
health GmbH.
