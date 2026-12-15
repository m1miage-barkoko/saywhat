import pytest

from app import benchmark
from app.evaluation import Score

ACCEPTED = {"wer": 0.05, "speaker_accuracy": 0.9}


def test_cases_are_recordings_with_a_reference(tmp_path):
    for name in ("a.m4a", "a.txt", "b.mp3", "notes.txt", "c.wav", "c.txt", "baseline.json"):
        (tmp_path / name).touch()

    assert [case.name for case in benchmark.find_cases(tmp_path)] == ["a", "c"]


@pytest.mark.parametrize(
    ("errors", "speaker_accuracy", "problems"),
    [
        (5, 0.9, 0),  # same scores
        (3, 0.95, 0),  # better
        (5, 0.897, 0),  # within the tolerance
        (6, 0.9, 1),  # one more error in 100 words
        (5, 0.8, 1),
        (6, None, 2),
    ],
)
def test_regressions(errors, speaker_accuracy, problems):
    result = Score(reference_words=100, errors=errors, speaker_accuracy=speaker_accuracy)

    assert len(benchmark.regressions(result, ACCEPTED)) == problems


def test_no_baseline_means_no_regression():
    assert benchmark.regressions(Score(100, 50, 0.1), None) == []


def test_a_name_ending_in_en_is_an_english_case(tmp_path):
    for name in ("talk_en.mp4", "talk_en.txt", "call.m4a", "call.txt"):
        (tmp_path / name).touch()

    assert {case.name: case.language for case in benchmark.find_cases(tmp_path)} == {
        "call": "fr",
        "talk_en": "en",
    }


def test_a_case_can_bring_its_own_context_and_vocabulary(tmp_path):
    for name in ("call.m4a", "call.txt", "call.context.txt", "call.vocab.txt"):
        (tmp_path / name).touch()

    [case] = benchmark.find_cases(tmp_path)

    assert case.context_file == tmp_path / "call.context.txt"
    assert case.vocabulary_file == tmp_path / "call.vocab.txt"
