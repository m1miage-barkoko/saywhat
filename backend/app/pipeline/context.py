"""Context and vocabulary for the transcription model.

Whisper can be given a short text that it treats as what was said just before
the audio (its "prompt"). Writing the topic of the conversation and the correct
spelling of rare words there (names, places, jargon) makes the model use them.
On the bundled test recording full of rare words, it brings the errors from 7
to 0, and it leaves recordings unrelated to the vocabulary unchanged.

Vocabulary files are plain text (.txt, UTF-8), as many as needed:

    # comment
    Kowalczyk
    Divalto, WMS, EDI          several terms on one line
    Signati -> Sygnatis        a past mistake: only the right spelling is used
"""

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from app.pipeline.errors import PipelineError
from app.pipeline.types import MAX_CONTEXT_CHARS

VOCABULARY_SUFFIX = ".txt"
_CORRECTION = re.compile(r"\s*(?:->|=>|→)\s*")


@dataclass(frozen=True)
class Prompt:
    text: str | None
    dropped: list[str]  # vocabulary terms left out because the prompt was full
    terms: list[str]  # vocabulary terms in the prompt


def parse_vocabulary(text: str) -> list[str]:
    terms = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = _CORRECTION.split(line)[-1]  # "wrong -> right": keep "right"
        terms += [term.strip() for term in re.split(r"[,;]", line) if term.strip()]
    return terms


def read_vocabulary(path: Path) -> list[str]:
    """Terms of a vocabulary file, or of every .txt file in a folder (by name, subfolders too)."""
    if path.is_dir():
        files = sorted(
            p
            for p in path.rglob(f"*{VOCABULARY_SUFFIX}")
            if not any(part.startswith(".") for part in p.relative_to(path).parts)
        )
    elif path.is_file():
        files = [path]
    else:
        raise PipelineError(f"Vocabulary not found: {path}")
    terms = []
    for file in files:
        try:
            # utf-8-sig: files saved by some editors start with an invisible marker.
            terms += parse_vocabulary(file.read_text(encoding="utf-8-sig"))
        except UnicodeDecodeError as exc:
            raise PipelineError(
                f"{file.name} is not a UTF-8 text file.",
                hint="Save it as plain text (UTF-8) and try again.",
            ) from exc
    return terms


def merge_terms(*groups: Iterable[str]) -> list[str]:
    """All terms in order, without duplicates (ignoring case)."""
    seen: set[str] = set()
    merged = []
    for term in (term for group in groups for term in group):
        if term.casefold() not in seen:
            seen.add(term.casefold())
            merged.append(term)
    return merged


def build_prompt(context: str | None, vocabulary: list[str], fits: Callable[[str], bool]) -> Prompt:
    """The prompt given to the model: the context, then the vocabulary.

    `fits` tells whether a text fits in the model's prompt. When the vocabulary
    does not fit, the last terms are left out (list the most important first).
    """
    context = (context or "").strip()
    if context and context[-1] not in ".!?…":
        context += "."
    kept = list(vocabulary)
    while True:
        parts = [context, ", ".join(kept) + "." if kept else ""]
        text = " ".join(part for part in parts if part)
        if not text:
            return Prompt(None, [], [])
        if fits(text):
            return Prompt(text, vocabulary[len(kept) :], kept)
        if not kept:
            raise PipelineError(
                "The context is too long for the transcription model.",
                hint=f"Keep it to a sentence or two ({MAX_CONTEXT_CHARS} characters at most).",
            )
        kept.pop()
