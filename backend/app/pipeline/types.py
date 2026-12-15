"""Data types shared by the pipeline, the API, the database and the exports.

Pipeline steps exchange these types only, never library objects (pandas frames,
pyannote annotations…), so any step can be replaced by another implementation.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from app.pipeline.model_registry import WHISPER_MODELS

Language = Literal["fr", "en"]  # language spoken in the recording

MAX_CONTEXT_CHARS = 300  # a sentence or two: about 110 tokens, so the vocabulary keeps room


@dataclass(frozen=True, slots=True)
class SpeakerTurn:
    """A stretch of time during which one speaker talks (diarization output)."""

    start: float
    end: float
    speaker: str


class Word(BaseModel):
    text: str
    # Seconds. None when forced alignment could not place the word (typically
    # digits such as "1 200", absent from the French wav2vec2 alphabet).
    start: float | None = None
    end: float | None = None
    score: float | None = None
    # No per-word speaker: segments are cut wherever the speaker changes, so
    # Segment.speaker is the single source of truth (simpler renames/merges).


class RawSegment(BaseModel):
    """Transcriber output: a chunk of text with coarse timestamps."""

    start: float
    end: float
    text: str


class AlignedSegment(BaseModel):
    """Aligner output: one sentence with word-level timestamps."""

    start: float
    end: float
    text: str
    words: list[Word] = Field(default_factory=list)


class Segment(BaseModel):
    """One sentence (or part of a sentence) spoken by a single speaker."""

    id: int
    start: float
    end: float
    speaker: str
    text: str
    words: list[Word] = Field(default_factory=list)


class Speaker(BaseModel):
    # Stable identifier referenced by segments ("S1"). Never shown to the user,
    # so renaming a speaker only touches `label` and merging only rewrites ids.
    id: str
    label: str


class ProcessingInfo(BaseModel):
    whisper_model: str
    diarization_model: str | None
    device: str
    denoised: bool
    created_at: datetime
    step_seconds: dict[str, float] = Field(default_factory=dict)
    # Context and vocabulary exactly as given to the transcription model.
    prompt: str | None = None
    # Words removed because Whisper invented them (hallucinations.py).
    removed_words: int = 0


class Transcript(BaseModel):
    schema_version: Literal[1] = 1
    language: str = "fr"
    duration: float
    speakers: list[Speaker]
    segments: list[Segment]
    info: ProcessingInfo

    @property
    def diarized(self) -> bool:
        """Whether the speakers were separated (otherwise everything is one speaker)."""
        return self.info.diarization_model is not None

    def speaker_label(self, speaker_id: str) -> str:
        for speaker in self.speakers:
            if speaker.id == speaker_id:
                return speaker.label
        return speaker_id


class ProcessingOptions(BaseModel):
    """Per-recording choices made by the user before processing."""

    denoise: bool = True
    # Off by default: the text is the same either way, and separation costs time
    # (about 7 min for 1 h 30 on an M4).
    diarize: bool = False
    # Giving the number of speakers (exact, or a range) improves diarization a lot.
    num_speakers: int | None = Field(default=None, ge=1)
    min_speakers: int | None = Field(default=None, ge=1)
    max_speakers: int | None = Field(default=None, ge=1)
    language: Language = "fr"
    whisper_model: str | None = None  # None = default for the language
    # Topic, people, places: a sentence or two that guide the transcription (context.py).
    context: str | None = None
    # Correct spellings of rare words (names, places, jargon), most important first.
    vocabulary: list[str] = Field(default_factory=list)
    # Remove repetition loops and vocabulary echoes (hallucinations.py).
    remove_hallucinations: bool = True

    @model_validator(mode="after")
    def _check_context(self) -> Self:
        if self.context and len(self.context.strip()) > MAX_CONTEXT_CHARS:
            raise ValueError(
                f"The context is too long ({len(self.context.strip())} characters, "
                f"{MAX_CONTEXT_CHARS} at most): keep it to a sentence or two, "
                "and put lists of words in the vocabulary."
            )
        return self

    @model_validator(mode="after")
    def _check_model_language(self) -> Self:
        spec = WHISPER_MODELS.get(self.whisper_model or "")
        if spec and spec.french_only and self.language != "fr":
            raise ValueError(
                f"The model {spec.label} only transcribes French: leave the model "
                "to its default, or choose a multilingual one (large-v3)."
            )
        return self

    @model_validator(mode="after")
    def _check_speaker_counts(self) -> Self:
        if self.num_speakers is not None and (self.min_speakers or self.max_speakers):
            raise ValueError("Give either an exact number of speakers or a range, not both.")
        if self.min_speakers and self.max_speakers and self.min_speakers > self.max_speakers:
            raise ValueError("The minimum number of speakers is above the maximum.")
        return self
