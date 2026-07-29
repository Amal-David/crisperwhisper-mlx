"""Capture a trusted Hugging Face encoder/decoder oracle for parity checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from crisperwhisper_mlx.provenance import (
    UPSTREAM_REPO,
    UPSTREAM_REVISION,
    sha256_file,
    validate_upstream_snapshot,
)

LICENSE_WARNING = (
    "WARNING: source oracles contain Nyra-licensed Outputs and must stay private; "
    "do not commit or publish them."
)
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("verbatim", "intended"), default="verbatim")
    parser.add_argument("--language", default="en")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    model_path = args.model.expanduser().resolve()
    audio_path = args.audio.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not model_path.is_dir():
        parser.error("--model must be a local pinned checkpoint directory")
    if not audio_path.is_file():
        parser.error("--audio must be an existing local file")
    if output_path.is_relative_to(REPOSITORY_ROOT):
        parser.error("--output must be outside the repository")
    try:
        artifact_hashes = validate_upstream_snapshot(model_path)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    source_sha256 = artifact_hashes["model.safetensors"]
    print(LICENSE_WARNING, file=sys.stderr)

    import miniaudio

    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = (
        AutoModelForSpeechSeq2Seq.from_pretrained(
            model_path,
            dtype=torch.float16,
            attn_implementation="eager",
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        .to(args.device)
        .train(False)
    )
    raw = miniaudio.decode_file(str(audio_path), sample_rate=16_000, nchannels=1)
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
        encoder = model.model.encoder(
            input_features, return_dict=True
        ).last_hidden_state
        decoder = model.model.decoder(
            input_ids=decoder_ids,
            encoder_hidden_states=encoder,
            return_dict=True,
        ).last_hidden_state
        logits = model.proj_out(decoder)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        input_features=input_features.float().cpu().numpy(),
        encoder=encoder.float().cpu().numpy(),
        decoder=decoder.float().cpu().numpy(),
        logits=logits.float().cpu().numpy(),
        prompt_ids=np.asarray(prompt, dtype=np.int32),
        source_repo=np.asarray(UPSTREAM_REPO),
        source_revision=np.asarray(UPSTREAM_REVISION),
        source_sha256=np.asarray(source_sha256),
        source_artifact_sha256=np.asarray(
            json.dumps(artifact_hashes, sort_keys=True, separators=(",", ":"))
        ),
    )
    metadata = {
        "source_repo": UPSTREAM_REPO,
        "source_revision": UPSTREAM_REVISION,
        "source_sha256": source_sha256,
        "source_artifact_sha256": artifact_hashes,
        "model": str(model_path),
        "audio": str(audio_path),
        "audio_sha256": sha256_file(audio_path),
        "mode": args.mode,
        "language": args.language,
        "device": args.device,
        "torch": torch.__version__,
    }
    output_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
