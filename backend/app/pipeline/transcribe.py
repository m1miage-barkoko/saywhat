"""Speech-to-text with faster-whisper, through WhisperX's batched pipeline.

WhisperX first cuts the audio into speech regions with a voice-activity detector,
then decodes ~30 s chunks in batches. Compared to plain sequential Whisper this
is much faster on long recordings and far less prone to Whisper's "hallucination
loops" over silences or background noise.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np

from app.pipeline.base import ProgressCallback
from app.pipeline.hardware import DeviceProfile
from app.pipeline.types import RawSegment

# WhisperX's batches never retry a chunk that went wrong, so nothing stops a loop
# ("de bataille libre, de bataille libre, …") except forbidding a repeated sequence.
NO_REPEAT_NGRAM_SIZE = 5


class WhisperXTranscriber:
    def __init__(self, model_id: str, model_path: Path, device: DeviceProfile) -> None:
        import whisperx

        self.name = model_id
        self._batch_size = device.batch_size
        self._pipeline = whisperx.load_model(
            str(model_path),
            device=device.whisper_device,
            compute_type=device.whisper_compute_type,
            # Always given (here and per recording): auto-detection is slower and
            # can misfire on noise.
            language="fr",
            # The pyannote VAD weights ship inside the whisperx package: nothing to
            # download (the "silero" option would fetch code from GitHub at run time).
            vad_method="pyannote",
            threads=device.cpu_threads,
            asr_options={"no_repeat_ngram_size": NO_REPEAT_NGRAM_SIZE},
            local_files_only=True,
        )

    def prompt_fits(self, prompt: str) -> bool:
        # Whisper reads at most half its 448-token window, minus one, as prompt.
        # faster-whisper silently keeps only the END of a longer prompt, which
        # would cut the context: callers check first (context.build_prompt).
        limit = self._pipeline.model.max_length // 2 - 1
        return len(self._pipeline.tokenizer.encode(" " + prompt.strip())) <= limit

    def transcribe(
        self,
        audio: np.ndarray,
        progress: ProgressCallback | None = None,
        prompt: str | None = None,
        language: str = "fr",
    ) -> list[RawSegment]:
        # The prompt is an option of the loaded model: set it for this recording
        # only. WhisperX gives it to every ~30 s chunk.
        options = self._pipeline.options
        self._pipeline.options = replace(options, initial_prompt=prompt)
        try:
            result = self._pipeline.transcribe(
                audio,
                batch_size=self._batch_size,
                language=language,
                # Given explicitly: on a language change, WhisperX 3.8.6 otherwise
                # reuses the task as a token id and fails.
                task="transcribe",
                progress_callback=(lambda pct: progress(pct / 100)) if progress else None,
            )
        finally:
            self._pipeline.options = options
        return [
            RawSegment(start=seg["start"], end=seg["end"], text=seg["text"].strip())
            for seg in result["segments"]
            if seg["text"].strip()
        ]
