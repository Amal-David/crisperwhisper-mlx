# CrisperWhisper MLX

An experimental, parity-first MLX port of CrisperWhisper 2.0 for Apple
Silicon. It preserves the model's explicit `verbatim` and `intended` control
prompts and converts the Hugging Face Whisper checkpoint into MLX-native
weights with a complete tensor-accounting manifest.

## Current status

This is an early research release. The short-form (up to 30 seconds), greedy,
unquantized path is implemented. Longform continuation, speculative decoding,
hotwords, Verbatimize, hallucination repair, and word timestamps remain held
until they pass source-relative parity and quality gates.

## Install

```bash
pip install -e .
```

## Convert the upstream model

Download `nyralabs/CrisperWhisper2.0_small` at revision
`dbb990d5817659bfe2033835fb6e696ee18ebca0`, accept its license, then run:

```bash
crisperwhisper-mlx-convert /path/to/upstream-snapshot ./crisperwhisper-small-mlx
```

The converter writes `weights.safetensors`, preserves tokenizer and processor
metadata, and emits `WEIGHT_MAP.json` with an explanation for every source
tensor. Converted weights are a derivative of the upstream model and are not
MIT-licensed.

## Transcribe

```bash
crisperwhisper-mlx sample.wav \
  --model ./crisperwhisper-small-mlx \
  --mode verbatim \
  --language en
```

Use `--mode intended` for the cleaned transcript.

## Evaluation policy

The port is evaluated in four separate layers:

1. waveform/log-mel preprocessing;
2. encoder hidden states and decoder logits;
3. greedy token identity and mode behavior;
4. end-to-end quality and real-time factor on representative speech.

Speed claims are not made unless the compared runs have identical inputs,
decoding, quality, dtype, and hardware. Model-generated transcripts are not
checked into this repository because the upstream license separately restricts
Outputs.

## Licensing

The code in this repository is MIT-licensed. CrisperWhisper weights, converted
weights, configuration/tokenizer artifacts, and model Outputs are governed by
the [nyra health Non-Commercial Research License](https://huggingface.co/nyralabs/CrisperWhisper2.0_small/blob/dbb990d5817659bfe2033835fb6e696ee18ebca0/LICENSE.md).
They cannot be used commercially or in production without a separate license
from Nyra. See [NOTICE](NOTICE).

This project is independent and is not affiliated with or endorsed by nyra
health GmbH.

