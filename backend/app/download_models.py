"""Download the AI models — the only SayWhat command that uses the network.

    uv run python -m app.download_models                         # default model
    uv run python -m app.download_models --model large-v3-turbo  # another one
    uv run python -m app.download_models --all                   # every transcription model
    uv run python -m app.download_models --language en           # what English needs

Already-downloaded models are skipped, so it is safe to run again. Afterwards,
SayWhat works entirely offline.
"""

import argparse
import sys
from collections.abc import Callable
from functools import partial

from app.config import get_settings
from app.pipeline import model_registry as registry
from app.pipeline.errors import PipelineError


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    settings.use_local_model_dirs()  # before any download library is imported
    parser = argparse.ArgumentParser(
        prog="python -m app.download_models", description=__doc__.split("\n\n")[0]
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--model", choices=list(registry.WHISPER_MODELS))
    group.add_argument("--all", action="store_true", help="all transcription models")
    parser.add_argument(
        "--language", choices=["fr", "en"], default="fr", help="language to transcribe"
    )
    args = parser.parse_args(argv)

    language_default = (
        settings.whisper_model if args.language == "fr" else registry.ENGLISH_WHISPER_MODEL
    )
    default = args.model or language_default
    model_ids = list(registry.WHISPER_MODELS) if args.all else [default]
    tasks: list[tuple[str, Callable[[], object]]] = []
    for model_id in model_ids:
        spec = registry.get_whisper_spec(model_id)
        tasks.append(
            (
                f"Transcription: {spec.label} (~{spec.download_gb:g} GB)",
                partial(
                    registry.whisper_model_path,
                    model_id,
                    models_dir=settings.models_dir,
                    download=True,
                ),
            )
        )
    tasks += [
        (
            f"Word alignment: {'French' if args.language == 'fr' else 'English'} wav2vec2 (360 MB)",
            partial(_align_model, args.language),
        ),
        ("Sentence splitting: NLTK punkt", registry.download_sentence_splitter),
        (
            f"Diarization: {settings.diarization_model} (35 MB)",
            partial(
                registry.diarization_model_path,
                settings.diarization_model,
                token=settings.hf_token,
                download=True,
            ),
        ),
        (
            f"Noise reduction: DeepFilterNet {registry.DEEPFILTER_VERSION} (30 MB)",
            partial(registry.deepfilter_binary_path, settings.bin_dir, download=True),
        ),
    ]

    failures = 0
    for label, task in tasks:
        print(f"• {label}…", flush=True)
        try:
            task()
        except PipelineError as exc:
            failures += 1
            print(f"  ✗ {exc}", flush=True)
        else:
            print("  ✓ ready", flush=True)

    if failures:
        print(f"\n{failures} item(s) missing. Fix the problems above and run this command again.")
        return 1
    print("\nAll set. SayWhat can now run offline.")
    return 0


def _align_model(language: str) -> None:
    if not registry.align_model_ready(language):
        registry.download_align_model(language)


if __name__ == "__main__":
    sys.exit(main())
