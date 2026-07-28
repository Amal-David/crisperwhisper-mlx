"""Capture a trusted Hugging Face encoder/decoder oracle for parity checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("verbatim", "intended"), default="verbatim")
    parser.add_argument("--language", default="en")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    import miniaudio

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model,
        dtype=torch.float16,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
    ).to(args.device).eval()
    raw = miniaudio.decode_file(args.audio, sample_rate=16_000, nchannels=1)
    waveform = np.frombuffer(raw.samples, dtype=np.int16).astype(np.float32) / 32768.0
    input_features = processor.feature_extractor(
        waveform,
        sampling_rate=16_000,
        return_tensors="pt",
    ).input_features.to(args.device, torch.float16)

    gc = model.generation_config
    tags = "".join(f"[{args.mode}_{index}]" for index in range(1, 6))
    prompt = processor.tokenizer.encode(tags, add_special_tokens=False) + [
        model.config.decoder_start_token_id,
        gc.lang_to_id[f"<|{args.language}|>"],
        gc.task_to_id["transcribe"],
        gc.no_timestamps_token_id,
    ]
    decoder_ids = torch.tensor([prompt], device=args.device)

    with torch.no_grad():
        encoder = model.model.encoder(input_features, return_dict=True).last_hidden_state
        decoder = model.model.decoder(
            input_ids=decoder_ids,
            encoder_hidden_states=encoder,
            return_dict=True,
        ).last_hidden_state
        logits = model.proj_out(decoder)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        input_features=input_features.float().cpu().numpy(),
        encoder=encoder.float().cpu().numpy(),
        decoder=decoder.float().cpu().numpy(),
        logits=logits.float().cpu().numpy(),
        prompt_ids=np.asarray(prompt, dtype=np.int32),
    )
    metadata = {
        "model": str(args.model),
        "audio": str(args.audio),
        "mode": args.mode,
        "language": args.language,
        "device": args.device,
        "torch": torch.__version__,
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()

