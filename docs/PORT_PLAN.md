# Port plan and release gates

Source: `nyralabs/CrisperWhisper2.0_small`  
Pinned revision: `dbb990d5817659bfe2033835fb6e696ee18ebca0`  
Route: Whisper automatic speech recognition plus encoder-decoder transformer  
Initial target: Apple M4 Pro, MLX 0.32, MLX-Audio 0.3

## Required gates

- 100% of source tensors mapped or explicitly explained.
- MLX log-mel features compared with the Hugging Face feature extractor.
- Encoder and decoder-logit parity on deterministic fixtures.
- Exact greedy-token comparison in verbatim and intended modes.
- Representative disfluency, repetition, vocal-event, silence, and ordinary
  speech evaluation.
- Word-boundary evaluation before exposing word timestamps.
- Long-audio seam evaluation before exposing longform.
- Unquantized quality before any quantized release.
- Complete upstream license and NOTICE in every converted-weight repository.

## Deliberately deferred

- Longform continuation and chunk stitching.
- Word timing and forced alignment.
- Speculative decoding.
- Quantization and compilation.
- Production or commercial use.

