"""Cases taken from a real transcript, where the corrected version marks them as artefacts."""

import pytest

from app.pipeline.hallucinations import (
    collapse_repetitions,
    is_vocabulary_echo,
    remove_hallucinations,
)
from app.pipeline.types import AlignedSegment, Word

VOCABULARY = [
    "GLIMS", "prescripteur", "code-barres", "cyto", "dans DEFGEN", "cytogénétique",
    "caryotype", "prescription connectée", "types de CR", "ta proc",
]  # fmt: skip


def sentence(text: str, start: float = 0.0) -> AlignedSegment:
    words = [Word(text=w, start=start + i, end=start + i + 0.5) for i, w in enumerate(text.split())]
    return AlignedSegment(start=start, end=start + len(words), text=text, words=words)


def texts(words: list[Word]) -> str:
    return " ".join(w.text for w in words)


def test_a_repetition_loop_is_cut_back_to_one_word():
    words = sentence("Et, euh, j'ai pas, euh, " + "pas, " * 14 + "pas.").words

    assert texts(collapse_repetitions(words)) == "Et, euh, j'ai pas, euh, pas."


def test_a_short_repetition_is_speech():
    words = sentence("Non, non, non, non, c'est pas ça.").words

    assert collapse_repetitions(words) == words


def test_the_kept_word_keeps_the_timing_of_the_first_one():
    [kept] = collapse_repetitions(sentence("CYTOG, " * 8 + "CYTOG.", start=10).words)

    assert (kept.text, kept.start) == ("CYTOG.", 10)


@pytest.mark.parametrize(
    "text",
    [
        "GLIMS, prescripteur, code-barres, cyto, dans DEFGEN, cytogénétique, caryotype, "
        "prescription connectée, caryotype, prescription connectée, ta proc.",
        "GLIMS, types de CR, un ID.",
        "GLIMS, cytogénétique, cyto, dans DEFGEN, cytogénétique, c'est lequel que tu "
        "apportes un nom, c'est un nom, c'est un nom.",
    ],
)
def test_vocabulary_copied_into_a_silence_is_an_echo(text):
    assert is_vocabulary_echo(text, VOCABULARY)


@pytest.mark.parametrize(
    "text",
    [
        "Donc, la détection de la demande GLIMS, elle marche ou pas ?",
        "Le code-barres.",
        "C'est parti, GLIMS.",
        "Le prescripteur, il le voit dans DEFGEN, et le caryotype aussi, mais pas le reste.",
    ],
)
def test_real_sentences_using_the_vocabulary_are_kept(text):
    assert not is_vocabulary_echo(text, VOCABULARY)


def test_no_vocabulary_means_no_echo():
    assert not is_vocabulary_echo("GLIMS, cyto, caryotype.", [])


def test_remove_hallucinations():
    sentences = [
        sentence("GLIMS, GLIMS, " + "glos, " * 40 + "glos."),  # loop, then echo
        sentence("Vous l'avez lancé, c'est terminé, bon, " + "c'est, " * 49 + "c'est", start=60),
        sentence("Donc, la détection de la demande GLIMS, elle marche ?", start=120),
    ]

    cleaned, removed = remove_hallucinations(sentences, VOCABULARY)

    assert [s.text for s in cleaned] == [
        "Vous l'avez lancé, c'est terminé, bon, c'est",
        "Donc, la détection de la demande GLIMS, elle marche ?",
    ]
    assert removed == 43 + 49
