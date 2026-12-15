# Roadmap

What SayWhat does today, what comes next, and the ideas kept for later. Accuracy comes before speed: a feature only ships if the non-regression benchmark shows no loss of accuracy.

## Done

- **Milestone 1: command-line pipeline.** Conversion, noise reduction, transcription and word alignment, all local, with speaker separation on request (`--diarize`). Results saved as JSON and as text.
- **Non-regression benchmark.** Reference recordings with corrected transcripts; every version is scored (word error rate and speaker accuracy) against the last accepted scores.
- **Context and vocabulary.** A short description of the conversation and lists of correctly spelled words (names, places, jargon), given as text, files or a folder, so the model spells them right.
- **Invented text removed.** Repetition loops and vocabulary echoes (the prompt written back in silences) are taken out of the transcript.
- **Light noise reduction and loop prevention.** Noise reduction limited to 20 dB and repeated sequences forbidden while decoding: on a real meeting, corrected words found went from 63.2% to 67.9% and words in loops from 227 to 0.
- **English and videos.** `--language en` transcribes English with Whisper large-v3 and an English alignment model; videos are read through their sound track.

## Next

- **Milestone 2: local API, background job queue and SQLite database.**
- **Milestones 3 to 6: web interface, transcript editing, exports, search, Linux and Windows testing.**

## Future issues

Kept for later, roughly in order of value.

- **Out of memory during word alignment.** One run on the Mac GPU stopped with `MPS backend out of memory` after the full transcription, while another project was open; the cause is not established. Falling back to the CPU would avoid losing the work: alignment took 73 s instead of 55 s on 49 min of audio.
- **Retry the chunks that go wrong.** WhisperX's batches never retry a chunk, and without noise reduction whole passages can be lost. Decoding such a chunk again could recover them.
- **Learn from corrections.** Once transcripts can be edited (milestone 3), turn recurring corrections into vocabulary automatically.
- **Apply corrections as replacements.** Use the `wrong -> right` lines of the vocabulary files to fix the text after transcription, not only as hints to the model. Never blindly: many left sides are ordinary words that were only wrong in one sentence (`l'unité -> UF` would also rewrite "l'unité de soins"). Offer them as suggestions in the editor, or only replace left sides marked as safe, and measure with the benchmark.
- **Pick the most relevant vocabulary.** The model reads about 220 tokens of prompt, about 50 rare words; beyond that, the last terms are left out. Choosing the terms that fit each recording would remove the limit.
- **Watch folder.** Drop a recording into a folder and find its transcript in a results folder, with no command to type.
- **Google Drive (optional).** Point the watch folder at a Google Drive folder synced by Google Drive for desktop, so recordings uploaded from a phone come back as transcripts. Needs the watch folder; the Mac must be on and awake.
- **Words at a change of speaker.** With `--diarize`, a word right at a turn change can go to the previous speaker: on `vocabulary_fr`, "Divalto ?" is given to the wrong person (speaker accuracy 98.5%). Worth investigating in the speaker attribution step.
- **Recognise known voices.** Keep the voice fingerprint of each named speaker and name them automatically in new recordings.
- **Fine-tune the transcription model on corrected recordings.** Heavy on a laptop and risky with only a few hours of audio: only worth it with a large set of corrected transcripts.
- **Local language-model post-correction.** A small local model rereads the transcript with the vocabulary. Heavy, and it can invent text.
