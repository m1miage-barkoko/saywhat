import pytest

from app.pipeline.__main__ import _build_parser, _wants_diarization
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
