import pytest
from pydantic import ValidationError

from app.config import Settings
from app.pipeline.__main__ import _build_parser, _vocabulary, _wants_diarization
from app.pipeline.runner import whisper_model_for
from app.pipeline.types import ProcessingOptions


def test_speakers_are_not_separated_by_default():
    assert ProcessingOptions().diarize is False


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], False),
        (["--diarize"], True),
        (["--speakers", "3"], True),
        (["--min-speakers", "2"], True),
        (["--max-speakers", "4"], True),
    ],
)
def test_diarization_is_on_request(options, expected):
    args = _build_parser().parse_args(["meeting.m4a", *options])

    assert _wants_diarization(args) is expected


def test_raw_keeps_whisper_text():
    assert ProcessingOptions().remove_hallucinations is True
    assert _build_parser().parse_args(["meeting.m4a", "--raw"]).raw is True


def test_french_by_default():
    assert ProcessingOptions().language == "fr"
    assert _build_parser().parse_args(["meeting.m4a"]).language == "fr"


def test_english_uses_a_multilingual_model():
    settings = Settings()

    assert whisper_model_for(ProcessingOptions(), settings) == settings.whisper_model
    assert whisper_model_for(ProcessingOptions(language="en"), settings) == "large-v3"
    chosen = ProcessingOptions(language="en", whisper_model="large-v3-turbo")
    assert whisper_model_for(chosen, settings) == "large-v3-turbo"


def test_a_french_only_model_cannot_transcribe_english():
    with pytest.raises(ValidationError, match="only transcribes French"):
        ProcessingOptions(language="en", whisper_model="bofenghuang/whisper-large-v3-french")


def test_english_leaves_the_french_vocabulary_folder_out(tmp_path):
    folder = tmp_path / "vocabulary"
    folder.mkdir()
    (folder / "chu.txt").write_text("GLIMS\n", encoding="utf-8")
    (tmp_path / "talk.txt").write_text("Kubernetes\n", encoding="utf-8")
    settings = Settings(data_dir=tmp_path)

    def terms(*argv):
        return _vocabulary(_build_parser().parse_args(["talk.mp4", *argv]), settings)[0]

    assert terms() == ["GLIMS"]
    assert terms("--language", "en") == []
    assert terms("--language", "en", "--vocab", str(tmp_path / "talk.txt")) == ["Kubernetes"]
