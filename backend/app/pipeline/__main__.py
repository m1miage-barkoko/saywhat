"""Command-line pipeline (milestone 1).

    uv run python -m app.pipeline enregistrement.m4a [options]
    uv run python -m app.pipeline talk.mp4 --language en

Prints the transcript on stdout (speaker-labelled with --diarize), progress on stderr, and writes
the full result (words, timestamps, speakers) as JSON, plus the transcript as
text with and without speakers. --context and --vocab help the model with the
topic and the spelling of rare words (see context.py).
"""

import argparse
import sys
import time
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

from app import privacy
from app.config import Settings, get_settings
from app.pipeline.context import merge_terms, read_vocabulary
from app.pipeline.errors import PipelineError
from app.pipeline.model_registry import WHISPER_MODELS
from app.pipeline.runner import (
    STEP_LABELS,
    STEPS,
    LocalModels,
    TranscriptionPipeline,
    whisper_model_for,
)
from app.pipeline.segments import format_plain_text, format_transcript
from app.pipeline.types import ProcessingOptions


def main(argv: list[str] | None = None) -> int:
    # First thing, before any model code imports huggingface_hub (both raise otherwise).
    privacy.enforce_offline()
    settings = get_settings()
    settings.use_local_model_dirs()
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        context = (
            args.context_file.read_text(encoding="utf-8-sig") if args.context_file else args.context
        )
        vocabulary, vocabulary_sources = _vocabulary(args, settings)
    except (OSError, PipelineError) as exc:
        parser.error(str(exc))

    try:
        options = ProcessingOptions(
            denoise=not args.no_denoise,
            diarize=_wants_diarization(args),
            num_speakers=args.speakers,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers,
            whisper_model=args.model,
            context=context,
            vocabulary=vocabulary,
            remove_hallucinations=not args.raw,
            language=args.language,
        )
    except ValidationError as exc:
        parser.error("; ".join(err["msg"].removeprefix("Value error, ") for err in exc.errors()))

    if warning := settings.synced_folder_warning():
        print(warning, file=sys.stderr)

    from app.pipeline.hardware import detect_device  # imports torch: a few seconds

    device = detect_device(
        args.device or settings.device,
        batch_size=settings.batch_size,
        cpu_threads=settings.cpu_threads,
    )
    print(f"Hardware: {device.description}", file=sys.stderr)
    print(f"Model: {whisper_model_for(options, settings)}", file=sys.stderr)
    if options.context:
        print(f"Context: {options.context.strip()}", file=sys.stderr)
    if vocabulary:
        sources = ", ".join(vocabulary_sources)
        print(f"Vocabulary: {len(vocabulary)} term(s) from {sources}", file=sys.stderr)

    work_dir = args.work_dir or settings.data_dir / "cli" / args.input.stem
    skipped = {"denoise"} if args.no_denoise else set()
    if not options.diarize:
        skipped.add("diarize")
    progress = _ConsoleProgress(skipped)
    started = time.perf_counter()
    try:
        result = TranscriptionPipeline(LocalModels(settings, device)).run(
            args.input, work_dir, options, progress
        )
    except PipelineError as exc:
        progress.interrupt()
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        progress.interrupt()
        print("Interrupted.", file=sys.stderr)
        return 130

    if dropped := result.dropped_vocabulary:
        shown = ", ".join(dropped[:10]) + (", …" if len(dropped) > 10 else "")
        print(
            f"Warning: the vocabulary is longer than the model can read; "
            f"{len(dropped)} term(s) were left out: {shown}. "
            "Put the most important terms first, or keep one vocabulary per topic.",
            file=sys.stderr,
        )

    transcript = result.transcript
    if transcript.info.removed_words:
        print(
            f"Removed {transcript.info.removed_words} word(s) Whisper invented "
            "(repetition loops, vocabulary copied into silences). --raw keeps them.",
            file=sys.stderr,
        )
    output = args.output or work_dir / "transcript.json"
    text_output = output.with_suffix(".txt")
    plain_output = output.with_name(f"{output.stem}_plain.txt")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
    text_output.write_text(format_transcript(transcript) + "\n", encoding="utf-8")
    plain_output.write_text(format_plain_text(transcript) + "\n", encoding="utf-8")

    elapsed = time.perf_counter() - started
    counts = (
        f"{len(transcript.speakers)} speaker(s), {len(transcript.segments)} segments"
        if transcript.diarized
        else f"{len(transcript.segments)} sentences"
    )
    print(
        f"\n{counts}. {transcript.duration:.0f} s of audio processed in {elapsed:.0f} s "
        f"(×{transcript.duration / elapsed:.1f} real time).",
        file=sys.stderr,
    )
    print(f"JSON: {output}", file=sys.stderr)
    print(f"Text: {text_output}", file=sys.stderr)
    print(f"Plain text: {plain_output}", file=sys.stderr)
    print(f"Audio: {result.audio_path}", file=sys.stderr)
    if result.denoised_audio_path:
        print(f"Denoised audio: {result.denoised_audio_path}", file=sys.stderr)
    print(file=sys.stderr)
    print(format_transcript(transcript))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.pipeline",
        description=(
            "Transcribe a French (or English) recording or video, and separate the "
            "speakers on request. "
            "Everything runs on this computer."
        ),
    )
    parser.add_argument(
        "input", type=Path, help="audio or video file (m4a, mp3, wav, ogg, amr, mp4, mov…)"
    )
    parser.add_argument(
        "--language",
        choices=["fr", "en"],
        default="fr",
        help="language spoken (default: fr). English uses Whisper large-v3 and no "
        "vocabulary folder",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="JSON file to write; the .txt files go next to it (default: in --work-dir)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="folder for intermediate audio files (default: data/cli/<file name>)",
    )
    parser.add_argument(
        "--model", choices=list(WHISPER_MODELS), help="transcription model (default: from .env)"
    )
    parser.add_argument("--no-denoise", action="store_true", help="skip noise reduction")
    parser.add_argument(
        "--diarize", action="store_true", help="separate the speakers (who said what; slower)"
    )
    parser.add_argument(
        "--speakers", type=int, help="exact number of speakers, if known (implies --diarize)"
    )
    parser.add_argument(
        "--min-speakers", type=int, help="minimum number of speakers (implies --diarize)"
    )
    parser.add_argument(
        "--max-speakers", type=int, help="maximum number of speakers (implies --diarize)"
    )
    parser.add_argument(
        "--device", choices=["auto", "cuda", "mps", "cpu"], help="force the hardware to use"
    )
    context = parser.add_mutually_exclusive_group()
    context.add_argument(
        "--context", help="topic, people, places: a sentence or two that guide the transcription"
    )
    context.add_argument("--context-file", type=Path, help="the same, read from a text file")
    parser.add_argument(
        "--vocab",
        type=Path,
        action="append",
        help="vocabulary file, or folder of .txt files (repeatable): correct spellings of "
        "names and rare words",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="keep Whisper's text as is: no removal of repetition loops or vocabulary copies",
    )
    parser.add_argument(
        "--no-vocabulary-folder",
        action="store_true",
        help="do not use the vocabulary folder (data/vocabulary or SAYWHAT_VOCABULARY_DIR)",
    )
    return parser


def _wants_diarization(args: argparse.Namespace) -> bool:
    """--diarize, or a number of speakers: giving one means wanting them separated."""
    counts = (args.speakers, args.min_speakers, args.max_speakers)
    return args.diarize or any(n is not None for n in counts)


def _vocabulary(args: argparse.Namespace, settings: Settings) -> tuple[list[str], list[str]]:
    """Terms from --vocab first (the most specific), then from the vocabulary folder."""
    paths = list(args.vocab or [])
    folder = settings.vocabulary_folder
    # The folder holds the vocabulary of French meetings: not for English recordings.
    if not args.no_vocabulary_folder and args.language == "fr" and folder.is_dir():
        paths.append(folder)
    groups = [read_vocabulary(path) for path in paths]
    used = [path.name for path, terms in zip(paths, groups, strict=True) if terms]
    return merge_terms(*groups), used


class _ConsoleProgress:
    """One line per step; updated in place when stderr is a terminal."""

    def __init__(self, skipped: set[str], stream: TextIO = sys.stderr) -> None:
        self._skipped = skipped
        self._stream = stream
        self._live = stream.isatty()
        self._done: set[str] = set()
        self._started: dict[str, float] = {}
        self._pending_line = False

    def __call__(self, step: str, fraction: float) -> None:
        if step in self._done:
            return
        self._started.setdefault(step, time.perf_counter())
        label = f"[{STEPS.index(step) + 1}/{len(STEPS)}] {STEP_LABELS[step]}"
        if fraction >= 1.0:
            self._done.add(step)
            status = (
                "skipped"
                if step in self._skipped
                else f"done in {time.perf_counter() - self._started[step]:.1f} s"
            )
            line = f"\r{label:<42} {status}\033[K" if self._live else f"{label}: {status}"
            self._write(line + "\n")
            self._pending_line = False
        elif self._live:
            self._write(f"\r{label:<42} {fraction:4.0%}\033[K")
            self._pending_line = True

    def interrupt(self) -> None:
        if self._pending_line:
            self._write("\n")

    def _write(self, text: str) -> None:
        self._stream.write(text)
        self._stream.flush()


if __name__ == "__main__":
    sys.exit(main())
