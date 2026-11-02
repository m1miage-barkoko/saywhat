import random
from datetime import UTC, datetime

import pytest

from app.evaluation import edit_distance, normalize, parse_reference, score, speaker_accuracy
from app.pipeline.types import ProcessingInfo, Segment, Speaker, Transcript


def transcript(*turns: tuple[str, str]) -> Transcript:
    return Transcript(
        duration=10,
        speakers=[Speaker(id=s, label=s) for s in dict.fromkeys(s for s, _ in turns)],
        segments=[
            Segment(id=i, start=i, end=i + 1, speaker=speaker, text=text)
            for i, (speaker, text) in enumerate(turns)
        ],
        info=ProcessingInfo(
            whisper_model="m", diarization_model="d", device="cpu", denoised=True,
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
        ),
    )  # fmt: skip


def slow_edit_distance(a: list[str], b: list[str]) -> int:
    table = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            substitution = table[i - 1][j - 1] + (a[i - 1] != b[j - 1])
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1, substitution)
    return table[-1][-1]


def test_normalize_ignores_case_punctuation_and_apostrophe_style():
    assert normalize("D’accord, l'adresse du NOUVEL entrepôt ?") == [
        "d'", "accord", "l'", "adresse", "du", "nouvel", "entrepôt",
    ]  # fmt: skip
    assert normalize("après-midi") == ["après", "midi"]


@pytest.mark.parametrize(
    ("ref", "hyp", "expected"),
    [
        ("a b c", "a b c", 0),
        ("a b c", "a x c", 1),  # substitution
        ("a b c", "a c", 1),  # deletion
        ("a b c", "a b b c", 1),  # insertion
        ("a b c", "", 3),
        ("", "a b", 2),
        ("le chat dort", "chat dort bien", 2),
    ],
)
def test_edit_distance(ref, hyp, expected):
    assert edit_distance(ref.split(), hyp.split()) == expected


def test_edit_distance_matches_the_textbook_algorithm():
    rng = random.Random(0)
    for _ in range(200):
        a = rng.choices("abcd", k=rng.randint(0, 12))
        b = rng.choices("abcd", k=rng.randint(0, 12))
        assert edit_distance(a, b) == slow_edit_distance(a, b)


def test_reference_with_timestamps_and_speakers():
    reference = parse_reference(
        "[00:00:00] Speaker 1: Bonjour Claire.\n\n[00:00:04] Claire : Bonjour !\n"
    )

    assert reference.words == ["bonjour", "claire", "bonjour"]
    assert reference.speakers == ["Speaker 1", "Speaker 1", "Claire"]


def test_reference_without_labels_on_every_line_is_plain_text():
    reference = parse_reference("Bonjour.\nNote : il est 10:30.")

    assert reference.speakers is None
    assert reference.words == ["bonjour", "note", "il", "est", "10", "30"]


def test_speaker_names_are_matched_automatically():
    ref = ["a", "b", "c", "d"]
    names = ["Claire", "Claire", "Marc", "Marc"]
    accuracy = speaker_accuracy(ref, names, ref, ["S2", "S2", "S1", "S1"])

    assert accuracy == 1.0


def test_speaker_accuracy_counts_words_given_to_the_wrong_speaker():
    ref = ["a", "b", "c", "d"]
    accuracy = speaker_accuracy(ref, ["X", "X", "Y", "Y"], ref, ["S1", "S1", "S1", "S2"])

    assert accuracy == 0.75


def test_score_of_a_transcript():
    result = score(
        "Speaker 1: Bonjour Claire, on en est où ?\nSpeaker 2: Bonjour, c'est noté.",
        transcript(("S1", "Bonjour Claire, on en est ou ?"), ("S2", "Bonjour, c'est noté.")),
    )

    assert (result.reference_words, result.errors) == (10, 1)  # "ou" instead of "où"
    assert result.wer == pytest.approx(0.1)
    assert result.speaker_accuracy == 1.0


def test_score_without_speakers_in_the_reference():
    result = score("Bonjour Claire.", transcript(("S1", "Bonjour Claire.")))

    assert (result.errors, result.speaker_accuracy) == (0, None)


def test_empty_reference_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        score("\n", transcript(("S1", "Bonjour")))
