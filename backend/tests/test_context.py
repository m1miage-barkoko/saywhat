from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.pipeline.context import build_prompt, merge_terms, parse_vocabulary, read_vocabulary
from app.pipeline.errors import PipelineError
from app.pipeline.types import ProcessingOptions


def fits_in(limit: int):
    return lambda text: len(text) <= limit


def test_parse_vocabulary():
    text = """
    # people
    Kowalczyk
    Divalto, WMS ; EDI

    Signati -> Sygnatis
    di valto => Divalto
    cardex → Kardex
    """

    assert parse_vocabulary(text) == [
        "Kowalczyk", "Divalto", "WMS", "EDI", "Sygnatis", "Divalto", "Kardex",
    ]  # fmt: skip


def test_read_a_folder_of_vocabulary_files(tmp_path):
    (tmp_path / "b-places.txt").write_text("Vénissieux", encoding="utf-8")
    (tmp_path / "a-people.txt").write_text("﻿Kowalczyk", encoding="utf-8")  # with a BOM
    (tmp_path / "clients").mkdir()
    (tmp_path / "clients" / "acme.txt").write_text("Manutan", encoding="utf-8")
    (tmp_path / "notes.md").write_text("ignored", encoding="utf-8")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "old.txt").write_text("ignored", encoding="utf-8")

    assert read_vocabulary(tmp_path) == ["Kowalczyk", "Vénissieux", "Manutan"]


def test_missing_vocabulary_is_a_readable_error(tmp_path):
    with pytest.raises(PipelineError, match="not found"):
        read_vocabulary(tmp_path / "missing.txt")


def test_vocabulary_must_be_utf8(tmp_path):
    path = tmp_path / "latin1.txt"
    path.write_bytes("Vénissieux".encode("latin-1"))

    with pytest.raises(PipelineError, match="not a UTF-8"):
        read_vocabulary(path)


def test_merge_terms_keeps_the_first_spelling():
    assert merge_terms(["WMS", "Divalto"], ["divalto", "EDI", "wms"]) == ["WMS", "Divalto", "EDI"]


def test_prompt_is_the_context_then_the_vocabulary():
    prompt = build_prompt("Appel avec Ophélie", ["Kowalczyk", "Divalto"], fits_in(1000))

    assert prompt.text == "Appel avec Ophélie. Kowalczyk, Divalto."
    assert prompt.dropped == []


@pytest.mark.parametrize(
    ("context", "vocabulary", "expected"),
    [
        (None, [], None),
        ("  ", [], None),
        ("Réunion d'équipe !", [], "Réunion d'équipe !"),
        (None, ["WMS"], "WMS."),
    ],
)
def test_prompt_parts_are_optional(context, vocabulary, expected):
    assert build_prompt(context, vocabulary, fits_in(1000)).text == expected


def test_last_terms_are_left_out_when_the_prompt_is_full():
    prompt = build_prompt("Appel.", ["Kowalczyk", "Divalto", "Tchakaloff"], fits_in(26))

    assert prompt.text == "Appel. Kowalczyk, Divalto."
    assert prompt.dropped == ["Tchakaloff"]
    assert prompt.terms == ["Kowalczyk", "Divalto"]


def test_context_that_does_not_fit_is_an_error():
    with pytest.raises(PipelineError, match="too long"):
        build_prompt("A very long context", ["WMS"], fits_in(5))


def test_options_reject_a_context_longer_than_a_few_sentences():
    ProcessingOptions(context="x" * 300)
    with pytest.raises(ValidationError, match="too long"):
        ProcessingOptions(context="x" * 301)


def test_vocabulary_folder_setting(tmp_path):
    assert Settings(data_dir=tmp_path).vocabulary_folder == tmp_path / "vocabulary"
    custom = Path("/somewhere/words")
    assert Settings(data_dir=tmp_path, vocabulary_dir=custom).vocabulary_folder == custom
