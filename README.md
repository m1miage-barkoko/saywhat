# SayWhat

**Local** transcription of French conversations, with optional speaker separation. English works too.

Give it a phone recording (m4a, mp3, wav…) or a video (mp4, mov…) and SayWhat returns its text, one sentence per line:

```
[00:00:00] Bonjour Claire, alors pour la livraison de mardi, on en est où ?
[00:00:04] Bonjour, oui, il faudra prévoir 2 palettes, et le camion arrive vers 10 heures.
```

With `--diarize`, it also tells the voices apart (`Speaker 1`, `Speaker 2`…):

```
[00:00:00] Speaker 1: Bonjour Claire, alors pour la livraison de mardi, on en est où ?
[00:00:04] Speaker 2: Bonjour, oui, il faudra prévoir 2 palettes, et le camion arrive vers 10 heures.
```

> **Status: milestone 1 of 6.** The pipeline works from the command line. The API, web interface, editing and exports come in the next milestones: see [ROADMAP.md](ROADMAP.md).
> French comes first: the default model and the vocabulary are made for it. English works with `--language en` (see "English and videos").

## Privacy

Recordings contain other people's voices and confidential information.

- **Everything runs on your computer.** No audio and no text is sent to an external service.
- Only **one command** uses the network: `python -m app.download_models`, which downloads the models once. After that, SayWhat forces Hugging Face's offline mode (`app/privacy.py`) and works without a connection.
- **Telemetry is forcibly disabled.** By default, pyannote.audio 4 sends usage statistics (file duration, number of speakers) to `otel.pyannote.ai`, and Hugging Face sends its own. SayWhat turns both off before they are loaded (tests check this).
- Data is stored in `data/` (configurable). **Do not put this folder in a synced folder** (iCloud Drive, Dropbox, OneDrive…): your recordings would be uploaded. SayWhat shows a warning if it is.

## Compatibility

| System | Status |
|---|---|
| macOS on Apple Silicon (M1 and later) | **tested** (MacBook Air M4, 16 GB) |
| macOS on Intel | **not supported**: PyTorch 2.8 no longer publishes Intel Mac builds |
| Linux (x86_64, arm64) | configured, not tested yet |
| Windows (x86_64) | configured, not tested yet |

Linux and Windows will be tested in milestone 6. On those systems an NVIDIA GPU makes everything faster but is not required.

- **Memory**: 16 GB recommended. The measured peak is 5 GB, so 8 GB may work, but this has not been tested.
- **Disk space**: about 6 GB free (1 GB of Python dependencies, about 4 GB of models), plus the recordings you transcribe.
- **Internet**: needed only once, for the installation and the model download.

## Installation

> **Not a developer?** Follow the step-by-step guide instead: [how-to-install.md](how-to-install.md).

Check [Compatibility](#compatibility) first.

1. **Prerequisites**: [ffmpeg](https://ffmpeg.org) and [uv](https://docs.astral.sh/uv/) (which installs the right Python version by itself).

   | System | Command |
   |---|---|
   | macOS | `brew install ffmpeg uv` |
   | Linux (Debian/Ubuntu) | `sudo apt install ffmpeg`, then `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
   | Windows | `winget install Gyan.FFmpeg astral-sh.uv` |

2. **Python dependencies** (about 1 GB, including PyTorch):

   ```bash
   cd backend
   uv sync
   ```

3. **Hugging Face token** (see below), then **download the models** (about 4 GB, stored in `data/models/`: nothing is written to your home folder):

   ```bash
   uv run python -m app.download_models
   ```

   Safe to run again: anything already downloaded is skipped. For English, also run `uv run python -m app.download_models --language en` (3.5 GB more).

### Hugging Face token

The diarization model [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1) is free but "gated": you must accept its terms of use.

1. Create an account on [huggingface.co](https://huggingface.co/join).
2. Log in, open the [model page](https://huggingface.co/pyannote/speaker-diarization-community-1), fill in the short form at the top of the page and click **Agree and access repository**.
3. Create a **Read** token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
4. At the project root: `cp .env.example .env`, then set `HF_TOKEN=hf_...`.

The token is only used for the download. Afterwards the model loads from disk, with no token and no network. You can then remove it from `.env` and revoke it.

## Usage (milestone 1: command line)

```bash
cd backend
uv run python -m app.pipeline ~/Downloads/meeting.m4a
```

The text is printed in the terminal. Everything is saved in `data/cli/<file name>/`:

| File | Contents |
|---|---|
| `transcript.json` | the full result: words, timestamps, speakers |
| `transcript.txt` | the text as printed: one line per sentence with its timestamp (per speaker turn, with the speaker, with `--diarize`) |
| `transcript_plain.txt` | the words only: one sentence per line (one paragraph per speaker turn with `--diarize`) |
| `audio.wav`, `audio_denoised.wav` | the converted and denoised audio, to compare them |

The original file is never modified.

| Option | Effect |
|---|---|
| `--diarize` | separate the speakers (who said what). Off by default: the text is the same, and it adds about 7 min per 1 h 30 |
| `--speakers 3` | separate the speakers, knowing their exact number (greatly improves separation) |
| `--min-speakers 2 --max-speakers 4` | or a range |
| `--no-denoise` | skip noise reduction (the default is light: see "Noise reduction" below) |
| `--language en` | the recording is in English (see "English and videos") |
| `--model large-v3-turbo` | another transcription model (see below) |
| `-o result.json` | where to write the JSON (the `.txt` files go next to it) |
| `--context "Appel avec madame Kowalczyk au sujet de l'ERP"` | describe the conversation: topic, people, places (see below) |
| `--context-file context.txt` | the same, read from a file |
| `--vocab words.txt` | right spellings of names and rare words: a file or a folder, repeatable |
| `--no-vocabulary-folder` | ignore the vocabulary folder for this run |
| `--raw` | keep Whisper's text as is (see "Invented text" below) |

## Which recording format?

SayWhat converts every file to 16 kHz mono before transcribing, so what matters is how much the recording lost when it was made:

- **Best**: lossless files, WAV or FLAC, or the iPhone Voice Memos "Lossless" audio quality setting. Any sample rate of 16 kHz or more; mono is fine.
- **Very good**: AAC (`.m4a`) or MP3 at 128 kbit/s or more, as most phone recorders produce.
- **Avoid**: AMR and 3GP (phone-call codecs that cut everything above 4 kHz), and MP3 or AAC below 64 kbit/s.

The format barely changes the speed: decoding takes about a minute for 1 h 30, whatever the format. The recording conditions matter more than the format: phone close to the speakers, quiet room, no music.

## English and videos

A video works like a recording: SayWhat only uses its sound track (`.mp4`, `.mov`, `.mkv`, `.webm`…).

```bash
uv run python -m app.pipeline ~/Downloads/talk.mp4 --language en
```

With `--language en`:

- the model is Whisper `large-v3` (multilingual), because the default model only knows French;
- word alignment uses an English model;
- the vocabulary folder is left out, since it holds French meeting vocabulary. `--context` and `--vocab` still work, written in English.

Measured on `tests/data/dialogue_en.mp4` (32 s of English dialogue between two synthetic voices, as a video): no word wrong, the French test recordings unchanged. No real English recording has been measured yet; to measure one, see "Non-regression".

## Context and vocabulary

Whisper can be given a short text that it treats as what was said just before the recording. SayWhat puts there a description of the conversation and the right spelling of rare words, so the model writes "Kowalczyk" or "Divalto" instead of "Di Valto".

- **Context**: a sentence or two (300 characters at most), with `--context` or `--context-file`.
- **Vocabulary**: `.txt` files in UTF-8. One term per line, or several separated by commas. A `wrong -> right` line (or `=>`, `→`) records a past mistake: only the right spelling is used.

  ```text
  # People
  Kowalczyk, Tchakaloff
  # Past mistakes
  Signati -> Sygnatis
  Di Valto -> Divalto
  ```

- **Vocabulary folder**: every `.txt` file in `data/vocabulary/` (subfolders included) is used for every transcription. Another folder can be set with `SAYWHAT_VOCABULARY_DIR` in `.env`. `--vocab` adds files or folders for one recording; their terms come first.

Measured on `tests/data/vocabulary_fr.m4a` (27 s of rare names and jargon): word error rate 10.3% without context and vocabulary (7 words wrong: "Signati", "Di Valto", "Wms", "l'édit", "scu", "cardex", "Manutent"), 0% with them. The other test recording, unrelated to that vocabulary, scores the same with or without it.

Limits:

- The model reads about 220 tokens of prompt and a rare word takes about 4, so about 50 rare words fit, fewer with a long context. Beyond that, the last terms are left out and a warning names them: put the most important first, or keep one vocabulary per topic and pass it with `--vocab`.
- As a precaution, keep the vocabulary to words that can come up: every listed word is one more the model may pick when it hears something close.

The prompt actually used is saved in `transcript.json` (`info.prompt`).

## Invented text

Whisper sometimes writes text nobody said, in two ways that SayWhat removes after transcription (`app/pipeline/hallucinations.py`):

- **Repetition loops**: one word repeated dozens of times ("pas, pas, pas…"). A run of more than 4 identical words is cut back to one; "non, non, non, non" stays.
- **Vocabulary echo**: in a silence, Whisper writes its prompt back, so the vocabulary list appears in the text ("GLIMS, prescripteur, code-barres, cyto…"). A sentence is removed when at least 2 of its comma-separated parts are vocabulary terms and they make at least half of it.

On a real 1 h 15 recording, this removed 259 invented words (4 echoes, 6 loops), all marked as artefacts in its corrected transcript. The number of removed words is printed and saved in `transcript.json` (`info.removed_words`). `--raw` keeps Whisper's text untouched.

A long vocabulary gives Whisper more to echo: keep it to the words that matter. On that same kind of meeting, adding 22 terms to a list of 27 brought no measurable gain, and more of the prompt was copied into the text.

Whisper is also stopped while it writes: a sequence of 5 tokens cannot be repeated (`NO_REPEAT_NGRAM_SIZE` in `app/pipeline/transcribe.py`), which breaks a loop as it starts, so the sentence behind it often comes back. WhisperX's batches never retry a chunk that went wrong, so nothing else would. The cost is small: a phrase really said 3 times in a row can lose one repetition or get a typo.

## Noise reduction

Noise reduction is limited to 20 dB by default (`SAYWHAT_DENOISE_ATTEN_LIM_DB`): it keeps a little background, because removing all of it also damages the voices.

Measured on a real 49 min meeting, against its hand-corrected transcript, full noise removal without the repetition limit compared with the current defaults:

| | Before | Now |
|---|---|---|
| Corrected words found | 63.2% | 67.9% |
| Words in repetition loops | 227 | 0 |

The percentages are low because that transcript is not word for word: only the difference counts. On excerpts of the same meeting, no noise reduction at all wrote cleaner text but lost whole passages.

## Choosing a model

| Model | Accuracy | Measured speed (Apple M4, CPU) | Download |
|---|---|---|---|
| `bofenghuang/whisper-large-v3-french` (default) | best in French | ×2.5 real time | 3.1 GB |
| `large-v3-turbo` | very good | ×4.5 | 1.6 GB |
| `eustlb/distil-large-v3-fr` | good | ×4.6 | 1.5 GB (converted when downloaded) |
| `large-v3` | very good (multilingual), default for English | ≈ ×2.5 | 3.1 GB |

"×2.5 real time" means one hour of audio is transcribed in about 24 min. Measured on 3 min of dialogue, with the model already loaded, 6 threads and batches of 8. Diarization and alignment come on top.

**Total time for a 1 h 30 recording** (MacBook Air M4, 16 GB):

| Step | `large-v3-turbo` (measured) | default model |
|---|---|---|
| Conversion | 1 min | 1 min |
| Noise reduction | 4 min | 4 min |
| Transcription | 20 min | ≈ 36 min (estimated at ×2.5) |
| Word alignment | 2 min | 2 min |
| **Total** | **27 min** | **≈ 43 min** (estimate) |
| Speaker separation (GPU), only with `--diarize` | + 7 min | + 7 min |

Measured peak memory: 5 GB. The default model stays the most accurate one: accuracy comes before speed. For a faster result on a given file: `--model large-v3-turbo`.

- **NVIDIA GPU**: everything runs on the GPU in float16; keep the default model.
- **Apple Silicon Mac**: diarization and alignment use the GPU (Metal), but Whisper runs on the CPU (int8), because its engine, CTranslate2, has no Metal backend.
- **CPU only**: `large-v3-turbo` is twice as fast for similar accuracy. On a CPU the gain of the "fast" models is capped at about ×2: they make the decoder lighter, but the encoder, the most expensive part, is still large-v3's.

## How it works

```
original.m4a ─ffmpeg─► audio.wav (16 kHz mono, loudness normalised)
     └─ffmpeg 48 kHz─► DeepFilterNet3 ─► audio_denoised.wav
                                              │
          ┌───────────────────────────────────┴───────────────────────┐
  pyannote community-1 (--diarize)                faster-whisper (WhisperX, VAD + batches)
  who speaks when (exclusive diarization)                     │
          │                                       wav2vec2: timestamp for each word
          └──────────────► word → speaker attribution ◄───────┘
                           sentences split where the voice changes
```

Each step is an independent module in `backend/app/pipeline/` behind a common interface (`base.py`): one engine (for example an opt-in cloud service, later) can replace another without touching the rest.

A few non-obvious choices (explained in the code):

- **Exclusive diarization**: pyannote is called directly, because WhisperX only exposes regular diarization, where overlapping speech gives several speakers at once. The exclusive version gives a single speaker at each instant, which is what we need to give each word to one person (`assign_speakers.py`).
- **Untimed words**: the French alignment model's alphabet has no digits, so "1200" gets no timestamp and takes the speaker of the neighbouring word.
- **Small errors at boundaries**: a lone word attributed to another voice in the middle of a sentence is treated as a diarization inaccuracy and given back to its neighbours.
- **DeepFilterNet as a binary**: the `deepfilternet` Python package (last released in 2023) requires numpy < 2, which is incompatible with WhisperX (numpy ≥ 2.1). SayWhat uses the standalone program published by its authors (same DeepFilterNet3 model), checked against a pinned checksum.

## Pinned versions

| Package | Version | Why |
|---|---|---|
| whisperx | 3.8.6 | latest stable release (3.8.7 is a release candidate); uses pyannote 4 |
| torch / torchaudio | 2.8.0 | required by whisperx 3.8.6 (`~=2.8.0`). The `weights_only` pitfall of torch ≥ 2.6 does not affect pyannote 4: its models load correctly with torch 2.8 (verified). |
| pyannote.audio | 4.0.7 | needed for community-1 and its exclusive diarization |
| faster-whisper | 1.2.1 | latest release; whisperx requires ≥ 1.2 |
| ctranslate2 | 4.8.2 | recent but proven (4.8.4 was released the day the versions were pinned) |
| DeepFilterNet | 0.5.6 | latest published release (standalone binary) |

All transitive dependencies are locked in `backend/uv.lock`.

FFmpeg: any recent version. pyannote warns that `torchcodec` cannot find FFmpeg 4 to 7. This does not matter: SayWhat always hands it audio already decoded in memory (the warning is hidden).

## Uninstalling

Everything SayWhat installs or generates, inside the project and outside it, and the commands to remove it: [UNINSTALL.md](UNINSTALL.md).

## Development

```bash
cd backend
uv run pytest                 # fast tests (about 5 s)
uv run pytest -m models       # real models: end to end and non-regression (about 2 min)
uv run python -m app.benchmark   # accuracy on your own reference recordings
uv run ruff check . && uv run ruff format .
```

The test recordings in `backend/tests/data/` are French dialogues between two synthetic voices with background noise, generated by `backend/scripts/make_test_audio.sh` (macOS): `dialogue_fr.m4a` (32 s, everyday words) and `vocabulary_fr.m4a` (27 s, rare names and jargon, with its context and vocabulary files). `dialogue_en.mp4` is the first dialogue in English, as a video with a black picture.

### Non-regression

Every version must transcribe at least as accurately as the previous one. The benchmark (`app/benchmark.py`) transcribes recordings whose exact transcript is known, and scores each one:

- **word error rate**: words substituted, missing or added, divided by the number of words really said (case and punctuation ignored);
- **speaker accuracy**: share of the words given to the right speaker.

It compares them with the accepted scores in `baseline.json` and fails (exit code 1) when a recording gets worse.

- **Bundled recordings**: each `tests/data/` recording with a reference `.txt` is checked by `uv run pytest -m models`.
- **Your own recordings**: put `name.m4a` and `name.txt` (what was really said, for example a corrected `transcript.txt`) in `data/benchmark/`, which never goes to Git. Optional: `name.context.txt` and `name.vocab.txt`, the context and vocabulary for that recording (the vocabulary folder is not used, so scores only change when the code or these files do). Then run `uv run python -m app.benchmark`. The transcripts it produces are kept in `data/benchmark-results/` for comparison.
- **English**: a recording whose name ends in `_en` (`talk_en.mp4`) is transcribed as English.
- **Accepting new scores**, after a deliberate improvement or a new recording: `uv run python -m app.benchmark --update-baseline` (add `tests/data` for the bundled recordings).

Write numbers in a reference the way SayWhat writes them (digits): only words are compared, not their format. Scores depend slightly on the hardware: the bundled baseline was recorded on a MacBook Air M4.

## Troubleshooting

| Problem | Solution |
|---|---|
| `ffmpeg not found` | install ffmpeg (see Installation), then reopen the terminal |
| `… has not been downloaded yet` | `uv run python -m app.download_models` |
| `A Hugging Face token is needed` / `Access denied` | see "Hugging Face token"; check that the terms were accepted with the same account as the token |
| Poor transcription of a noisy file | run it again with `--no-denoise` and compare |
| `MPS backend out of memory` during word alignment | run it again with `--device cpu`: same text, and alignment took 73 s instead of 55 s on a 49 min recording |
| `the vocabulary is longer than the model can read` | put the most important terms first, or keep one vocabulary per topic and pass it with `--vocab` |
| "cloud-synced folder" warning | move the project out of iCloud Drive / Dropbox / OneDrive, or set `SAYWHAT_DATA_DIR` in `.env` |
