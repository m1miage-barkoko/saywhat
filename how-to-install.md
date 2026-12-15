# How to install and use SayWhat

This guide installs SayWhat without needing to know Git or programming: you only copy a few commands into the Terminal.

SayWhat turns a recording of a conversation in French into written text, and can also tell who said what. Everything happens on your own computer: your recordings are never sent anywhere.

## Contents

- [What you need](#what-you-need)
- [Step 1: Open the Terminal](#step-1-open-the-terminal)
- [Step 2: Install Homebrew](#step-2-install-homebrew)
- [Step 3: Install ffmpeg and uv](#step-3-install-ffmpeg-and-uv)
- [Step 4: Download SayWhat](#step-4-download-saywhat)
- [Step 5: Open the SayWhat folder in the Terminal](#step-5-open-the-saywhat-folder-in-the-terminal)
- [Step 6: Install the parts SayWhat needs](#step-6-install-the-parts-saywhat-needs)
- [Step 7: Get your Hugging Face access key](#step-7-get-your-hugging-face-access-key)
- [Step 8: Download the AI models](#step-8-download-the-ai-models)
- [Step 9: Transcribe a recording](#step-9-transcribe-a-recording)
- [Next time you use SayWhat](#next-time-you-use-saywhat)
- [If something goes wrong](#if-something-goes-wrong)
- [Removing SayWhat](#removing-saywhat)

## What you need

- **A Mac with an Apple chip (M1 or later).** Check in  → **About This Mac**: the **Chip** line must say "Apple M…". Intel Macs cannot run SayWhat. Windows and Linux are not supported yet.
- **16 GB of memory recommended** (shown in the same window). 8 GB may work but has not been tested.
- **About 6 GB of free disk space.**
- **An internet connection, only during installation.** Afterwards, SayWhat works offline.
- **About 30 minutes**, plus download time.

## Step 1: Open the Terminal

Open **Terminal** (Cmd + Space, then type `Terminal`).

![Spotlight search with the word Terminal typed in](docs/images/how-to-install/01-spotlight-terminal.png)

To run a command from this guide, paste it into the Terminal and press **Enter**. It has finished when a new line ending with `%` appears.

If the Terminal asks for your **password**, type your Mac login password and press **Enter**. Nothing appears on screen while you type: this is normal.

## Step 2: Install Homebrew

Homebrew is a widely used tool that installs other tools. Check whether you already have it:

```bash
brew --version
```

If you see `Homebrew` followed by a version number, skip to [Step 3](#step-3-install-ffmpeg-and-uv). If you see `command not found`, install it:

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

At the end, Homebrew shows a **Next steps** section with two or three commands. Run them one at a time: they let the Terminal find Homebrew.

![End of the Homebrew installation with the Next steps section](docs/images/how-to-install/02-homebrew-next-steps.png)

Then close the Terminal and open it again.

## Step 3: Install ffmpeg and uv

SayWhat needs two tools: `ffmpeg`, which reads audio files, and `uv`, which installs the rest.

```bash
brew install ffmpeg uv
```

## Step 4: Download SayWhat

1. On <https://github.com/m1miage-barkoko/saywhat>, click **Code**, then **Download ZIP**.

    ![GitHub page with the Code button open and Download ZIP highlighted](docs/images/how-to-install/03-github-download-zip.png)

2. Unzip it, rename the `saywhat-main` folder to `saywhat` and move it to your **home folder**.

> **Important:** do not put the folder on the Desktop or in Documents if your Mac syncs them with iCloud: your recordings would be uploaded to iCloud. The home folder is never synced.

## Step 5: Open the SayWhat folder in the Terminal

Type `cd` followed by a space, drag the `saywhat` folder onto the Terminal window to write its location, then press **Enter**.

![Terminal window after typing cd and dropping the saywhat folder](docs/images/how-to-install/05-terminal-drag-folder.png)

Then go into its `backend` folder:

```bash
cd backend
```

## Step 6: Install the parts SayWhat needs

```bash
uv sync
```

This downloads about 1 GB and takes a few minutes.

![Terminal at the end of the uv sync command](docs/images/how-to-install/06-uv-sync-done.png)

## Step 7: Get your Hugging Face access key

SayWhat uses a free AI model made by pyannote to tell the voices apart. It is hosted on Hugging Face, which requires a free account and an access key called a **token** to download it.

1. Create an account on <https://huggingface.co/join>.
2. While logged in, open <https://huggingface.co/pyannote/speaker-diarization-community-1>, fill in the short form at the top of the page (for example **Use case**: **Meeting note taker**) and click **Agree and access repository**.

    ![Hugging Face model page with the form and the Agree and access repository button](docs/images/how-to-install/07-huggingface-accept-conditions.png)

3. On <https://huggingface.co/settings/tokens>, click **Create new token**, choose the **Read** type, give it any name and click **Create token**. Copy the token: it starts with `hf_`.

    ![Hugging Face token page with the Read type selected](docs/images/how-to-install/08-huggingface-create-token.png)

4. Create the settings file and open it in TextEdit:

    ```bash
    cp ../.env.example ../.env && open -e ../.env
    ```

5. Paste your token right after `HF_TOKEN=`, with no space, then save and close TextEdit.

    ![TextEdit showing the HF_TOKEN line with a token pasted](docs/images/how-to-install/09-textedit-env-file.png)

> **Keep your token private:** never send it to anyone or post it online.

## Step 8: Download the AI models

```bash
uv run python -m app.download_models
```

This downloads about 3.5 GB and can take 5 to 20 minutes. When everything worked, the last line says **All set. SayWhat can now run offline.**

![Terminal showing the All set message](docs/images/how-to-install/10-download-models-done.png)

The token is no longer needed after this: you can delete it from `.env` and revoke it on <https://huggingface.co/settings/tokens>.

## Step 9: Transcribe a recording

1. Copy your recording to your Mac. Common formats work: m4a, mp3, wav, aac, ogg, opus, amr, 3gp, and videos (mp4, mov…), of which only the sound is used.
2. In the Terminal, type the command below followed by a space, without pressing **Enter**:

    ```bash
    uv run python -m app.pipeline
    ```

3. Drag your recording onto the Terminal window, then press **Enter**.

SayWhat shows its progress step by step. On a MacBook Air M4, a recording of 1 h 30 takes about 45 minutes. You can keep using your Mac, but leave the Terminal open.

When it is done, the text is shown in the Terminal, one line per sentence:

![Terminal showing a finished transcription, one timestamped line per sentence](docs/images/how-to-install/11-transcription-result.png)

Everything is saved in the `saywhat` folder, under `data/cli/` then the name of your recording: the text with speakers (`transcript.txt`) and the text alone (`transcript_plain.txt`).

**Tip:** to know who said what, add `--diarize` (about 7 more minutes for 1 h 30). If you know how many people speak, give their number instead: the separation is more reliable. For example, for 3 people:

```bash
uv run python -m app.pipeline --speakers 3
```

**Tip:** for a recording in English, download the English models once (about 3.5 GB):

```bash
uv run python -m app.download_models --language en
```

Then add `--language en` before dragging your recording:

```bash
uv run python -m app.pipeline --language en
```

**Tip:** if SayWhat misspells a name or a technical word, write its right spelling in a text file and put the file in the `data/vocabulary` folder, inside the `saywhat` folder (create it the first time). Every transcription then uses it. One term per line, or a past mistake followed by its fix:

```text
Kowalczyk
Signati -> Sygnatis
```

In TextEdit, choose **Format → Make Plain Text** before saving, and give the file a name ending in `.txt`.

You can also describe the conversation in a sentence or two, then drag your recording as in point 3:

```bash
uv run python -m app.pipeline --context "Appel avec madame Kowalczyk au sujet de la migration de l'ERP"
```

## Next time you use SayWhat

Nothing needs to be installed again, and no internet connection is needed:

1. Open the Terminal ([Step 1](#step-1-open-the-terminal)).
2. Go to the SayWhat folder ([Step 5](#step-5-open-the-saywhat-folder-in-the-terminal)).
3. Transcribe ([Step 9](#step-9-transcribe-a-recording)).

## If something goes wrong

| What you see | What to do |
|---|---|
| `command not found: brew` | Run the **Next steps** commands from [Step 2](#step-2-install-homebrew), then close and reopen the Terminal. |
| `command not found: uv` | Close and reopen the Terminal, then try again. If it persists, redo [Step 3](#step-3-install-ffmpeg-and-uv). |
| `No such file or directory` after `cd backend` | You are not in the SayWhat folder: redo [Step 5](#step-5-open-the-saywhat-folder-in-the-terminal). |
| `Access denied to the model` | Redo point 2 of [Step 7](#step-7-get-your-hugging-face-access-key), logged in with the same account as your token. |
| `A Hugging Face token is needed` | The token is missing from `.env`: redo points 4 and 5 of [Step 7](#step-7-get-your-hugging-face-access-key). |
| `has not been downloaded yet` | Redo [Step 8](#step-8-download-the-ai-models). |
| The text is poor on a very noisy recording | Try again without noise reduction: add `--no-denoise` before dragging the file. |

## Removing SayWhat

Everything SayWhat installs, and how to remove it all, is listed in [UNINSTALL.md](UNINSTALL.md).
