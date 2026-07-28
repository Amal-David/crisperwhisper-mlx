"""Source-faithful decoder prompt construction for CrisperWhisper 2.0.

The v2 training prompts place the mode-control tags first, continuation
context second, hotword controls third, and the Whisper language/task decoder
prefix last.  Hotwords are represented with the trained ``<htx>``/``<ehtx>``
control tokens here; constructing that prompt does not imply that a particular
checkpoint (including the standard small checkpoint) learned useful hotword
biasing.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal, Protocol

Mode = Literal["verbatim", "intended"]

VERBATIMIZE_START = "<vtx>"
VERBATIMIZE_END = "<evtx>"
HOTWORD_START = "<htx>"
HOTWORD_END = "<ehtx>"
CONTEXT_START = "<ctx>"
CONTEXT_END = "<ectx>"

PROMPT_MARKER_TOKENS = (
    VERBATIMIZE_START,
    VERBATIMIZE_END,
    HOTWORD_START,
    HOTWORD_END,
    CONTEXT_START,
    CONTEXT_END,
)

_MODE_MARKER_RE = re.compile(r"\[(?:verbatim|intended)_\d+\]")


class Tokenizer(Protocol):
    """Minimum tokenizer interface needed by the prompt builders."""

    def encode(self, text: str, *, add_special_tokens: bool) -> Sequence[int]: ...


def validate_no_reserved_markers(text: str, *, field: str = "text") -> None:
    """Reject prompt-control tokens embedded in caller-supplied text.

    This keeps public inputs from closing one control span and opening another.
    Trusted source-oracle callers can instead pass ``allow_reserved_markers=True``
    to a builder when byte-for-byte acceptance of upstream inputs is required.
    """

    marker = next((token for token in PROMPT_MARKER_TOKENS if token in text), None)
    if marker is None:
        match = _MODE_MARKER_RE.search(text)
        marker = match.group(0) if match else None
    if marker is not None:
        raise ValueError(f"{field} contains reserved prompt marker {marker!r}")


def _mode_tags(mode: Mode) -> str:
    if mode not in ("verbatim", "intended"):
        raise ValueError(f"Unknown mode: {mode!r}. Expected 'verbatim' or 'intended'.")
    return "".join(f"[{mode}_{index}]" for index in range(1, 6))


def _encode_with_prefix(
    tokenizer: Tokenizer,
    text: str,
    decoder_prefix: Sequence[int],
) -> list[int]:
    return [
        *(int(token) for token in tokenizer.encode(text, add_special_tokens=False)),
        *(int(token) for token in decoder_prefix),
    ]


def build_transcription_prompt(
    tokenizer: Tokenizer,
    decoder_prefix: Sequence[int],
    *,
    mode: Mode = "verbatim",
    context: str | None = None,
    hotwords: Sequence[str] | None = None,
    allow_reserved_markers: bool = False,
) -> list[int]:
    """Build a standard v2 transcription decoder prompt.

    ``decoder_prefix`` must be the caller's language-specific Whisper prefix
    (start-of-transcript, language, transcribe task, no-timestamps).  Its tokens
    are appended after all CrisperWhisper controls, matching the source model.

    Whitespace-only hotwords are omitted.  Remaining entries retain their
    original whitespace, ordering, duplicates, and punctuation.  The hotword
    markers reproduce the training control format but make no efficacy claim
    for checkpoints that were not trained for hotword biasing.
    """

    text = _mode_tags(mode)
    filtered_hotwords = [word for word in (hotwords or ()) if word.strip()]

    if not allow_reserved_markers:
        if context:
            validate_no_reserved_markers(context, field="context")
        for index, hotword in enumerate(filtered_hotwords):
            validate_no_reserved_markers(hotword, field=f"hotwords[{index}]")

    # This ordering is part of the training contract: context is constructed
    # before the hotword suffix.
    if context:
        text += f" {CONTEXT_START} {context} {CONTEXT_END}"
    if filtered_hotwords:
        text += f" {HOTWORD_START} {' '.join(filtered_hotwords)} {HOTWORD_END}"

    return _encode_with_prefix(tokenizer, text, decoder_prefix)


def build_verbatimize_prompt(
    tokenizer: Tokenizer,
    decoder_prefix: Sequence[int],
    transcript: str,
    *,
    allow_reserved_markers: bool = False,
) -> list[int]:
    """Build the v2 Verbatimize prompt from an intended transcript."""

    if not allow_reserved_markers:
        validate_no_reserved_markers(transcript, field="transcript")
    text = _mode_tags("verbatim")
    text += f" {VERBATIMIZE_START} {transcript.strip()} {VERBATIMIZE_END}"
    return _encode_with_prefix(tokenizer, text, decoder_prefix)
