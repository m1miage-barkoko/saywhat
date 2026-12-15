"""Non-regression benchmark: transcribe reference recordings and compare with the accepted scores.

    uv run python -m app.benchmark [FOLDER] [--update-baseline]

FOLDER (default: data/benchmark/) holds each recording next to its reference,
with the same name: `meeting.m4a` and `meeting.txt`, what was really said
(usually a corrected transcript.txt). Speakers are separated and scored only if
every line of the reference starts with a name ("Speaker 1: …").

A name ending in `_en` (`talk_en.mp4`) is transcribed as English.

Optional, same name too: `meeting.context.txt` and `meeting.vocab.txt`, the
context and vocabulary given for that recording (the vocabulary folder is not
used, so scores only change when the code or these files do).

`baseline.json` in the same folder keeps the accepted scores: the run fails
(exit code 1) when a recording scores worse, and --update-baseline accepts the
new scores.

The bundled test recordings form a benchmark too (tests/data/), checked by the
`models` tests on every run (tests/test_non_regression.py).
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from app import privacy
from app.config import get_settings
from app.evaluation import Score, parse_reference, score
from app.pipeline.context import read_vocabulary
from app.pipeline.convert import SUPPORTED_EXTENSIONS
from app.pipeline.errors import PipelineError
from app.pipeline.model_registry import WHISPER_MODELS
from app.pipeline.segments import format_transcript
from app.pipeline.types import Language, ProcessingOptions

BASELINE_FILE = "baseline.json"
# Run-to-run noise allowed before a change counts as a regression.
WER_TOLERANCE = 0.002  # 2 words in 1 000
SPEAKER_TOLERANCE = 0.005


@dataclass(frozen=True)
class Case:
    name: str
    audio: Path
    reference: Path

    @property
    def language(self) -> Language:
        return "en" if self.name.endswith("_en") else "fr"

    @property
    def context_file(self) -> Path:
        return self.audio.with_name(f"{self.name}.context.txt")

    @property
    def vocabulary_file(self) -> Path:
        return self.audio.with_name(f"{self.name}.vocab.txt")


def find_cases(folder: Path) -> list[Case]:
    """Every recording of `folder` that has a reference transcript with the same name."""
    return [
        Case(path.stem, path, path.with_suffix(".txt"))
        for path in sorted(folder.iterdir())
        if path.suffix.lower() in SUPPORTED_EXTENSIONS and path.with_suffix(".txt").is_file()
    ]


def run_case(pipeline, case: Case, work_dir: Path, whisper_model: str | None = None) -> Score:
    """Transcribe `case` like a normal run, keep its transcript.txt in `work_dir`, and score it.

    Speakers are separated (and scored) only when the reference names them: the
    text does not depend on it, and it costs time.
    """
    reference = case.reference.read_text(encoding="utf-8")
    options = ProcessingOptions(
        language=case.language,
        whisper_model=whisper_model,
        diarize=parse_reference(reference).speakers is not None,
        context=(
            case.context_file.read_text(encoding="utf-8-sig")
            if case.context_file.is_file()
            else None
        ),
        vocabulary=(
            read_vocabulary(case.vocabulary_file) if case.vocabulary_file.is_file() else []
        ),
    )
    result = pipeline.run(case.audio, work_dir, options)
    (work_dir / "transcript.txt").write_text(
        format_transcript(result.transcript) + "\n", encoding="utf-8"
    )
    return score(reference, result.transcript)


def load_baseline(folder: Path) -> dict[str, dict]:
    path = folder / BASELINE_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def baseline_entry(result: Score, whisper_model: str) -> dict:
    return {
        "wer": round(result.wer, 4),
        "errors": result.errors,
        "reference_words": result.reference_words,
        "speaker_accuracy": (
            None if result.speaker_accuracy is None else round(result.speaker_accuracy, 4)
        ),
        "whisper_model": whisper_model,
        "date": date.today().isoformat(),
    }


def regressions(result: Score, accepted: dict | None) -> list[str]:
    """What got worse than the accepted scores (empty: no regression)."""
    if accepted is None:
        return []
    problems = []
    if result.wer > accepted["wer"] + WER_TOLERANCE:
        problems.append(f"word error rate {_pct(result.wer)}, accepted {_pct(accepted['wer'])}")
    previous = accepted.get("speaker_accuracy")
    if previous is not None and (
        result.speaker_accuracy is None or result.speaker_accuracy < previous - SPEAKER_TOLERANCE
    ):
        problems.append(
            f"speaker accuracy {_pct(result.speaker_accuracy)}, accepted {_pct(previous)}"
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    privacy.enforce_offline()
    settings = get_settings()
    settings.use_local_model_dirs()
    args = _build_parser().parse_args(argv)
    folder: Path = args.folder or settings.data_dir / "benchmark"
    cases = find_cases(folder) if folder.is_dir() else []
    if not cases:
        print(
            f"No recording with a reference transcript in {folder}. Put `name.m4a` "
            "next to `name.txt` (what was really said), then run again.",
            file=sys.stderr,
        )
        return 1

    from app.pipeline.hardware import detect_device  # imports torch: a few seconds
    from app.pipeline.runner import LocalModels, TranscriptionPipeline, whisper_model_for

    device = detect_device(
        settings.device, batch_size=settings.batch_size, cpu_threads=settings.cpu_threads
    )
    pipeline = TranscriptionPipeline(LocalModels(settings, device))
    baseline = load_baseline(folder)
    model_line = args.model or "default for each language"
    print(f"Model: {model_line}\nHardware: {device.description}\n", file=sys.stderr)

    errors = worse = 0
    for case in cases:
        started = time.perf_counter()
        try:
            whisper_model = whisper_model_for(
                ProcessingOptions(language=case.language, whisper_model=args.model), settings
            )
            result = run_case(
                pipeline, case, settings.data_dir / "benchmark-results" / case.name, args.model
            )
        except (PipelineError, ValidationError) as exc:
            print(f"{case.name}: error: {exc}", file=sys.stderr)
            errors += 1
            continue
        accepted = baseline.get(case.name)
        problems = regressions(result, accepted)
        worse += bool(problems)
        if accepted is None:
            status = "new (no accepted score yet)"
        elif problems:
            status = "WORSE: " + "; ".join(problems)
        else:
            status = "ok"
        if accepted and accepted.get("whisper_model") != whisper_model:
            status += f" (accepted with {accepted.get('whisper_model')})"
        print(
            f"{case.name:<24} WER {_pct(result.wer):>6}  "
            f"speakers {_pct(result.speaker_accuracy):>6}  "
            f"{time.perf_counter() - started:5.0f} s  {status}"
        )
        if args.update_baseline:
            baseline[case.name] = baseline_entry(result, whisper_model)

    if args.update_baseline:
        (folder / BASELINE_FILE).write_text(
            json.dumps(baseline, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"\nAccepted scores saved to {folder / BASELINE_FILE}.", file=sys.stderr)
    elif worse:
        print(f"\n{worse} recording(s) got worse.", file=sys.stderr)
    print(f"Transcripts: {settings.data_dir / 'benchmark-results'}", file=sys.stderr)
    return 1 if errors or (worse and not args.update_baseline) else 0


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.benchmark",
        description="Transcribe reference recordings and compare with the accepted scores.",
    )
    parser.add_argument(
        "folder",
        type=Path,
        nargs="?",
        help="recordings and their reference .txt files (default: data/benchmark)",
    )
    parser.add_argument(
        "--update-baseline", action="store_true", help="accept the new scores as the reference"
    )
    parser.add_argument(
        "--model", choices=list(WHISPER_MODELS), help="transcription model (default: from .env)"
    )
    return parser


if __name__ == "__main__":
    sys.exit(main())
