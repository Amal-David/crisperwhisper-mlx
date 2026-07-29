# Port evidence and release gates

Source: `nyralabs/CrisperWhisper2.0_small`  
Pinned revision: `dbb990d5817659bfe2033835fb6e696ee18ebca0`  
Route: Whisper automatic speech recognition plus encoder-decoder transformer  
Verified dependency baseline: `mlx>=0.32,<0.33`, `mlx-audio==0.4.6`

This checklist separates implemented surfaces from verified evidence. An
implemented item is available for evaluation; it is not a claim that parity,
quality, or speed passed. Check a release gate only after retaining a real,
reproducible result outside Git and recording a license-safe aggregate here.

## Implementation status for v0.2

- [x] Deterministic conversion to `model.safetensors` with source/output hashes
  and complete tensor accounting in `WEIGHT_MAP.json`.
- [x] Short-form greedy `verbatim` and `intended` transcription.
- [x] Continuation-style long-form chunking with context and seam withholding.
- [x] Source-compatible hotword prompt construction. The standard small
  checkpoint was not trained for hotword boosting, so no boosting claim is
  made.
- [x] Verbatimize for one 30-second audio window.
- [x] Guarded token-repetition repair, enabled by default and independently
  disableable.
- [x] Cross-attention word-timestamp extraction, opt-in.
- [x] Guarded early-EOT recovery for long-form target decoding. It is enabled
  by default, only retries after timing/energy and EOT-confidence gates, and is
  skipped when strict speculative decoding is active.
- [x] Opt-in strict speculative verification with exact target-greedy checks.
  Same-model drafting proves exactness, not speed; no validated faster draft is
  available for the small checkpoint.
- [ ] Temperature-coverage fallback. It remains unsupported and the API fails
  explicitly when requested.
- [ ] Quantization or compilation release path.
- [ ] Commercial or production authorization from Nyra.

## Porter gate: conversion integrity

- [x] Run conversion from the pinned, gated upstream revision in a clean
  environment using the verified dependency baseline.
- [x] Confirm every source tensor is mapped or explicitly explained and that
  no target key is duplicated.
- [x] Retain the source and `model.safetensors` SHA-256 values plus dtype and
  tensor counts from `WEIGHT_MAP.json`.
- [x] Load the converted directory with strict weight checking.
- [x] Confirm every converted-weight distribution remains gated, binds each
  recipient to the upstream license, and includes the full upstream
  `LICENSE.md` plus an exact, unmodified `NOTICE`.

The v0.2 candidate was converted from source SHA-256
`9da67d3597cb8344568535bff5c0ae72be697a728480275ef58a104bc2dfdf77`.
Its FP16 `model.safetensors` SHA-256 is
`bb660c455a9514a652b080f0fe2d667191528957703373db72370ca907557719`;
481 source tensors are completely accounted for by 478 target tensors, and a
strict MLX-Audio load passed. The gated Hugging Face distribution was verified
at revision `e1670f9ccb54b48be720f2db6a34adeeac44fccb`: it is public but
access-controlled, contains the complete license and NOTICE, exposes only
`model.safetensors`, and reports the same converted SHA-256.

## Source-relative parity gates

- [ ] Compare MLX waveform/log-mel preprocessing with the Hugging Face feature
  extractor on deterministic fixtures.
- [ ] Compare encoder hidden states and decoder logits with the source oracle.
- [ ] Compare exact greedy-token identity in both `verbatim` and `intended`
  modes.
- [ ] Exercise continuation seams, timestamp-aware withholding, context carry,
  repetition repair, and early-EOT recovery on representative long audio.
- [ ] Evaluate disfluency, repetition, vocal-event, silence, ordinary speech,
  hotword prompts, and Verbatimize behavior against the source implementation.
- [ ] Evaluate word boundaries before making word-timestamp quality claims.
- [ ] Prove strict speculative output identity against target-only greedy
  decoding. Evaluate a genuinely smaller compatible draft before making any
  speed claim.
- [ ] Establish unquantized quality before evaluating a quantized release.

## Performance and release evidence

- [ ] Record real-time factor only with identical audio, decode settings,
  quality, dtype, warmup policy, and hardware.
- [ ] Record acceptance rate and target calls for any proposed faster draft;
  same-model evidence is excluded from speed claims.
- [ ] Run the offline unit and packaging tests on the release artifact.
- [ ] Review aggregate results for statements that the upstream license permits
  publishing.

## Evidence workflow

Install the optional oracle dependencies with
`python -m pip install -e '.[eval]'`. Capture the trusted Hugging Face fixture with
`scripts/capture_source_oracle.py`, then compare the converted checkpoint with
`scripts/compare_parity.py`. The scripts intentionally produce evidence rather
than changing the status above automatically.

Keep source oracles, generated transcripts, model Outputs, converted
`*.safetensors`, `reports/`, and `eval-results/` outside Git. This repository
should contain the reproducible procedure and permitted aggregate conclusions,
not upstream-governed generated artifacts.
