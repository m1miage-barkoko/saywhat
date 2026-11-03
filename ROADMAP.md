# Roadmap

What SayWhat does today, what comes next, and the ideas kept for later. Accuracy comes before speed: a feature only ships if the non-regression benchmark shows no loss of accuracy.

## Done

- **Milestone 1: command-line pipeline.** Conversion, noise reduction, transcription and word alignment, all local, with speaker separation on request (`--diarize`). Results saved as JSON and as text.
- **Non-regression benchmark.** Reference recordings with corrected transcripts; every version is scored (word error rate and speaker accuracy) against the last accepted scores.
- **Context and vocabulary.** A short description of the conversation and lists of correctly spelled words (names, places, jargon), given as text, files or a folder, so the model spells them right.
- **Invented text removed.** Repetition loops and vocabulary echoes (the prompt written back in silences) are taken out of the transcript.

## Next

- **Milestone 2: local API, background job queue and SQLite database.**
- **Milestones 3 to 6: web interface, transcript editing, exports, search, Linux and Windows testing.**

## Future issues

Kept for later, roughly in order of value.

- **Noise reduction only when it helps.** Noise reduction (DeepFilterNet) is on by default, but cleaning the audio can also make Whisper less accurate. Measure the word error rate with and without it on real recordings (`data/benchmark/`), then keep it, drop it, or turn it on only for noisy recordings.
- **Learn from corrections.** Once transcripts can be edited (milestone 3), turn recurring corrections into vocabulary automatically.
- **Apply corrections as replacements.** Use the `wrong -> right` lines of the vocabulary files to fix the text after transcription, not only as hints to the model. Never blindly: many left sides are ordinary words that were only wrong in one sentence (`l'unité -> UF` would also rewrite "l'unité de soins"). Offer them as suggestions in the editor, or only replace left sides marked as safe, and measure with the benchmark.
- **Pick the most relevant vocabulary.** The model reads about 220 tokens of prompt, about 50 rare words; beyond that, the last terms are left out. Choosing the terms that fit each recording would remove the limit.
- **Watch folder.** Drop a recording into a folder and find its transcript in a results folder, with no command to type.
- **Google Drive (optional).** Point the watch folder at a Google Drive folder synced by Google Drive for desktop, so recordings uploaded from a phone come back as transcripts. Needs the watch folder; the Mac must be on and awake.
- **Video files.** Accept `.mp4` and `.mov` recordings.
- **Words at a change of speaker.** With `--diarize`, a word right at a turn change can go to the previous speaker: on `vocabulary_fr`, "Divalto ?" is given to the wrong person (speaker accuracy 98.5%). Worth investigating in the speaker attribution step.
- **Recognise known voices.** Keep the voice fingerprint of each named speaker and name them automatically in new recordings.
- **Fine-tune the transcription model on corrected recordings.** Heavy on a laptop and risky with only a few hours of audio: only worth it with a large set of corrected transcripts.
- **Local language-model post-correction.** A small local model rereads the transcript with the vocabulary. Heavy, and it can invent text.
