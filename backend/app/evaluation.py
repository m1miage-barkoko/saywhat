"""Accuracy of a transcript against a reference: what was really said.

Two scores, used by the non-regression benchmark (benchmark.py):

- word error rate (WER): words substituted, deleted or inserted, divided by the
  number of words in the reference. Case and punctuation are ignored;
- speaker accuracy: among the words found in both texts, the share given to the
  right speaker. Names are matched automatically ("Speaker 1" may be "Claire").

A reference is plain text, usually a corrected `transcript.txt`: one line per
speaker turn, `[00:01:12] Speaker 1: text` (timestamps and labels optional).
"""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

from app.pipeline.types import Transcript

_TIMESTAMP = re.compile(r"^\[\d{1,2}:\d{2}:\d{2}\]\s*")
# "Speaker 1: text" or, with French typography, "Claire : text".
_SPEAKER = re.compile(r"^([^:\[\]]{1,40}?)\s*:\s+(.*)$")
# A word, with the apostrophe of an elision kept on its side: "l'adresse" → "l'", "adresse".
_WORD = re.compile(r"\w+'?")


@dataclass(frozen=True)
class Reference:
    words: list[str]
    speakers: list[str] | None  # speaker of each word; None when lines have no labels


@dataclass(frozen=True)
class Score:
    reference_words: int
    errors: int  # substitutions + deletions + insertions
    speaker_accuracy: float | None  # None when there is nothing to compare

    @property
    def wer(self) -> float:
        return self.errors / self.reference_words


def normalize(text: str) -> list[str]:
    """Lower-case words without punctuation, so only real recognition errors count."""
    text = unicodedata.normalize("NFC", text).lower().replace("’", "'").replace("‘", "'")
    return _WORD.findall(text)


def parse_reference(text: str) -> Reference:
    lines = [_TIMESTAMP.sub("", line.strip()) for line in text.splitlines() if line.strip()]
    labelled = [_SPEAKER.match(line) for line in lines]
    # Speakers only when every line has a label: a plain line such as "Note : …"
    # must not turn the whole reference into a two-speaker dialogue.
    if lines and all(labelled):
        words: list[str] = []
        speakers: list[str] = []
        for match in labelled:
            turn = normalize(match[2])
            words += turn
            speakers += [match[1].strip()] * len(turn)
        return Reference(words, speakers)
    return Reference(normalize(" ".join(lines)), None)


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Minimum number of word substitutions, deletions and insertions (Levenshtein).

    Computed one row at a time with numpy: memory stays proportional to one text,
    and 1 h 30 of speech (about 15 000 words) takes a few seconds.
    """
    ids = {word: i for i, word in enumerate(set(reference) | set(hypothesis))}
    hyp = np.array([ids[w] for w in hypothesis], dtype=np.int64)
    columns = np.arange(len(hyp) + 1)
    previous = columns.copy()
    for row, word in enumerate(reference, start=1):
        current = np.empty_like(previous)
        current[0] = row
        current[1:] = np.minimum(previous[1:] + 1, previous[:-1] + (hyp != ids[word]))
        # Insertions (current[j - 1] + 1), resolved for the whole row with a running minimum.
        previous = np.minimum.accumulate(current - columns) + columns
    return int(previous[-1])


def speaker_accuracy(
    ref_words: list[str], ref_speakers: list[str], hyp_words: list[str], hyp_speakers: list[str]
) -> float | None:
    matcher = SequenceMatcher(None, ref_words, hyp_words, autojunk=False)
    pairs = Counter(
        (ref_speakers[i + k], hyp_speakers[j + k])
        for i, j, size in matcher.get_matching_blocks()
        for k in range(size)
    )
    if not pairs:
        return None
    # Each hypothesis speaker becomes the reference speaker it shares the most words with.
    mapping: dict[str, str] = {}
    for ref_speaker, hyp_speaker in (pair for pair, _ in pairs.most_common()):
        if hyp_speaker not in mapping and ref_speaker not in mapping.values():
            mapping[hyp_speaker] = ref_speaker
    correct = sum(n for (ref, hyp), n in pairs.items() if mapping.get(hyp) == ref)
    return correct / pairs.total()


def score(reference_text: str, transcript: Transcript) -> Score:
    reference = parse_reference(reference_text)
    if not reference.words:
        raise ValueError("The reference transcript is empty.")
    hyp_words: list[str] = []
    hyp_speakers: list[str] = []
    for segment in transcript.segments:
        words = normalize(segment.text)
        hyp_words += words
        hyp_speakers += [segment.speaker] * len(words)
    return Score(
        reference_words=len(reference.words),
        errors=edit_distance(reference.words, hyp_words),
        speaker_accuracy=(
            speaker_accuracy(reference.words, reference.speakers, hyp_words, hyp_speakers)
            if reference.speakers is not None
            else None
        ),
    )
