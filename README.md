# CrisperWhisper MLX

An experimental, parity-first MLX port of CrisperWhisper 2.0 for Apple
Silicon. It preserves the model's `verbatim` and `intended` control prompts,
converts a pinned Hugging Face checkpoint deterministically, and exposes
short-form and continuation-style long-form inference.

## Status

Version 0.2 implements deterministic conversion, greedy transcription,
continuation beyond Whisper's 30-second window, source-compatible hotword
prompting, Verbatimize, guarded repetition repair, guarded early-EOT recovery,
cross-attention word timestamps, and opt-in strict speculative verification.
Implementation does not mean parity or quality has been established: the
release gates and their current evidence state are tracked in
[docs/PORT_PLAN.md](docs/PORT_PLAN.md).

Important limits:

- The standard `CrisperWhisper2.0_small` checkpoint was not trained for
  hotword boosting. Hotwords are accepted for source/API compatibility, but
  this checkpoint has no validated boosting guarantee.
- Strict speculative decoding is correctness-first. Same-model drafting proves
  exactness, not speed; it does not validate acceleration. No faster draft has
  been validated for the small checkpoint.
- Temperature-coverage fallback remains unsupported. Passing
  `temperature_fallback=True` to the API raises `NotImplementedError`.
- Early-EOT recovery is enabled by default for long-form, non-speculative
  decoding. It only retries after the word-placement and speech-tail gates
  detect a low-confidence early stop. It is skipped, with a warning, when
  strict speculation is active.
- Verbatimize processes one 30-second window and truncates longer audio with a
  warning.

## Install

Python 3.10 or newer and an Apple Silicon Mac are required for MLX inference.

```bash
python -m pip install .
```

For editable development plus the offline test suite:

```bash
python -m pip install -e '.[dev]'
```

The source-oracle and parity tools are intentionally optional because they
bring PyTorch and Transformers into the environment:

```bash
python -m pip install -e '.[eval]'
```

The verified runtime baseline is `mlx>=0.32,<0.33` with
`mlx-audio==0.4.6`.

## Convert the pinned checkpoint

Obtain gated access to `nyralabs/CrisperWhisper2.0_small`, accept its license,
and download revision
`dbb990d5817659bfe2033835fb6e696ee18ebca0`. Then run:

```bash
crisperwhisper-mlx-convert /path/to/upstream-snapshot ./crisperwhisper-small-mlx
```

The deterministic converter accepts only the pinned source weight hash and a
new or empty output directory. It writes `model.safetensors`, requires and
copies the complete tokenizer/processor/configuration metadata (including
`LICENSE.md`), adds `NOTICE`, and writes `WEIGHT_MAP.json`. The manifest records
the pinned source, hashes, dtype, and an explanation for every source tensor.
Converted weights and copied upstream artifacts are not MIT-licensed; see
[Licensing](#licensing).

The verified FP16 conversion is available from the gated
[`amal-david/CrisperWhisper2.0_small-MLX`](https://huggingface.co/amal-david/CrisperWhisper2.0_small-MLX)
repository after accepting the upstream non-commercial research license.

## CLI

Basic transcription:

```bash
crisperwhisper-mlx sample.wav \
  --model ./crisperwhisper-small-mlx \
  --mode verbatim \
  --language en
```

Use `--mode intended` for the cleaned transcript. Audio longer than 30 seconds
automatically uses overlapping continuation chunks. The source-compatible
defaults are a 30-second window, 26-second stride, 12 context words, and at
most two overlap words withheld from each non-final chunk:

```bash
crisperwhisper-mlx interview.wav \
  --model ./crisperwhisper-small-mlx \
  --chunk-duration 30 --stride 26 --context-words 12 --drop-words 2
```

Hotwords may be repeated; the standard small-checkpoint limitation above still
applies:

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

Repetition repair is enabled by default; opt out with
`--no-hallucination-mitigation`. Request word timings with
`--word-timestamps`. For a converted checkpoint without packaged
`alignment_heads`, supply one or more `--alignment-head LAYER:HEAD` values.
Results are printed as JSON, including chunk and word detail when requested.
The default timing path intentionally matches CrisperWhisper's full padded
window alignment. A final boundary can therefore extend a few tens of
milliseconds beyond the nominal clip duration; timestamps are not silently
clamped because that would break source compatibility.

Strict speculation must be enabled explicitly:

```bash
crisperwhisper-mlx sample.wav \
  --model ./crisperwhisper-small-mlx \
  --draft-model /path/to/compatible-draft \
  --speculative --speculative-k auto
```

Every draft proposal is verified token-by-token against target-greedy decoding.
Omitting `--speculative` leaves the ordinary target decode path active;
configuring a draft alone does not enable speculation.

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

Audio longer than 30 seconds uses continuation automatically. To opt into the
correctness-first verifier, construct with a compatible `draft_model` and pass
`speculative_decoding="strict"` to `transcribe`. A same-model draft is an
exactness check only; this project currently makes no speculative speed claim.

NumPy mono waveforms are also accepted. Pass their actual sample rate through
`sr`; resampling to 16 kHz uses SoXR.

## Porter and parity gates

Conversion accounting is the porter gate: every source tensor must be mapped
or explicitly justified in `WEIGHT_MAP.json`, with the source and converted
files hashed. Parity gates compare deterministic source-oracle features,
encoder states, decoder logits, greedy tokens, mode behavior, seams, word
boundaries, quality, and performance under matched conditions. See
[docs/PORT_PLAN.md](docs/PORT_PLAN.md) for the evidence checklist and commands.

Generated oracles, transcripts, reports, converted weights, and evaluation
results are intentionally ignored and must not be checked into Git. Publish
only aggregate evidence that is permitted by the upstream license. No parity,
quality, or speed gate is considered passed until a real result is recorded.

## Licensing

The independently authored code in this repository is MIT-licensed under
[LICENSE](LICENSE). CrisperWhisper weights, converted weights,
configuration/tokenizer/processor artifacts, and model Outputs retain the
[nyra health Non-Commercial Research License](https://huggingface.co/nyralabs/CrisperWhisper2.0_small/blob/dbb990d5817659bfe2033835fb6e696ee18ebca0/LICENSE.md).
They may not be used commercially or in production without a separate license
from Nyra.

Any Hugging Face distribution containing original or converted weights must
remain gated so every recipient is bound by that license. It must include the
complete upstream `LICENSE.md` and an exact, unmodified copy of
[NOTICE](NOTICE). The MIT license does not relicense the weights, copied model
assets, or Outputs.

This project is independent and is not affiliated with or endorsed by nyra
health GmbH.
