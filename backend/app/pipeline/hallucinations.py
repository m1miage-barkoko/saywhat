"""Remove text Whisper writes when there is nothing to transcribe.

Two failure modes, both seen on real recordings and marked as artefacts in their
corrected transcripts:

- repetition loops: one word repeated dozens of times ("pas, pas, pas, …" ×15,
  "A, A, A, …" ×84). A run longer than MAX_REPEATS is cut back to one word;
- vocabulary echo: in a silence, Whisper writes its prompt back, so the
  transcript gets the vocabulary list ("GLIMS, prescripteur, code-barres, …").
  A sentence made mostly of vocabulary terms separated by commas is removed.

Runs after alignment, on sentences with word timestamps.
"""

import re
from collections.abc import Iterable

from app.pipeline.types import AlignedSegment, Word

# "non, non, non, non" is speech; a fifth identical word in a row is a loop.
MAX_REPEATS = 4
# An echo has at least this many comma-separated items that are vocabulary terms…
MIN_ECHO_TERMS = 2
# …and they are at least this share of the sentence's items.
MIN_ECHO_SHARE = 0.5

_WORD = re.compile(r"\w+")


def _key(text: str) -> tuple[str, ...]:
    return tuple(_WORD.findall(text.lower().replace("’", "'")))


def collapse_repetitions(words: list[Word]) -> list[Word]:
    """Cut every run of more than MAX_REPEATS identical words back to one word."""
    kept: list[Word] = []
    i = 0
    while i < len(words):
        j = i
        while j + 1 < len(words) and _key(words[j + 1].text) == _key(words[i].text):
            j += 1
        if _key(words[i].text) and j - i + 1 > MAX_REPEATS:
            # The first word's timing, the last one's punctuation ("glos," … "glos.").
            kept.append(words[i].model_copy(update={"text": words[j].text}))
        else:
            kept += words[i : j + 1]
        i = j + 1
    return kept


def is_vocabulary_echo(text: str, vocabulary: Iterable[str]) -> bool:
    terms = {_key(term) for term in vocabulary} - {()}
    if not terms:
        return False
    items = [key for key in (_key(item) for item in text.split(",")) if key]
    hits = sum(item in terms for item in items)
    return hits >= MIN_ECHO_TERMS and hits >= MIN_ECHO_SHARE * len(items)


def remove_hallucinations(
    sentences: list[AlignedSegment], vocabulary: list[str]
) -> tuple[list[AlignedSegment], int]:
    """Sentences without repetition loops or vocabulary echoes, and the number of words removed.

    `vocabulary` is the list of terms actually given to the model in its prompt.
    """
    cleaned: list[AlignedSegment] = []
    removed = 0
    for sentence in sentences:
        words = collapse_repetitions(sentence.words)
        removed += len(sentence.words) - len(words)
        if len(words) < len(sentence.words):
            sentence = sentence.model_copy(
                update={"words": words, "text": " ".join(w.text for w in words)}
            )
        if is_vocabulary_echo(sentence.text, vocabulary):
            removed += len(words) if words else len(_key(sentence.text))
            continue
        cleaned.append(sentence)
    return cleaned, removed
