#!/usr/bin/env bash
# Regenerates the bundled test recordings: dialogues between two synthetic voices,
# with light background noise, encoded like a phone recording (or a video).
#
#   tests/data/dialogue_fr.m4a     ~32 s, everyday words
#   tests/data/vocabulary_fr.m4a   ~27 s, rare names and jargon (context and vocabulary)
#   tests/data/dialogue_en.mp4     English, as a video with a black picture
#
# Usage: scripts/make_test_audio.sh [dialogue|vocabulary|english]   (default: all)
#
# Requires macOS (`say` with the voices "Thomas", "Amélie", "Daniel" and
# "Samantha") and ffmpeg with libx264.
# The generated files are committed, so other platforms never need to run this.
# Each has a reference transcript next to it (same name, .txt); to benchmark real
# recordings, see app/benchmark.py.
set -euo pipefail

cd "$(dirname "$0")/.."
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

voice_a="Thomas"   # fr_FR, male
voice_b="Amélie"   # fr_CA, female

dialogue_lines=(
  "A|Bonjour Claire, alors pour la livraison de mardi, on en est où ?"
  "B|Bonjour. Oui, il faudra prévoir deux palettes, et le camion arrive vers dix heures."
  "A|D'accord. Est-ce que le client a confirmé l'adresse du nouvel entrepôt ?"
  "B|Pas encore. Je l'appelle cet après-midi et je vous envoie un mail."
  "A|Parfait. N'oubliez pas la facture, le montant est de mille deux cents euros."
  "B|C'est noté. On se rappelle jeudi pour faire le point."
  "A|Très bien, merci et bonne journée."
  "B|Merci, à jeudi."
)

vocabulary_lines=(
  "A|Bonjour madame Kowalczyk, c'est Ophélie, de chez Sygnatis."
  "B|Bonjour Ophélie. Vous appelez pour la migration vers Divalto ?"
  "A|Oui, le WMS doit être branché sur l'EDI avant la fin du mois."
  "B|D'accord, je préviens monsieur Tchakaloff, à l'entrepôt de Vénissieux."
  "A|Parfait. Envoyez-moi la liste des SKU et le fichier Kardex par mail."
  "B|Entendu, je vous l'envoie ce soir avec le devis de Manutan."
)

english_lines=(
  "A|Hi Emma, about the delivery on Tuesday, where are we?"
  "B|Hi. We will need two pallets, and the truck arrives around ten o'clock."
  "A|Okay. Has the customer confirmed the address of the new warehouse?"
  "B|Not yet. I will call them this afternoon and send you an email."
  "A|Great. Don't forget the invoice, the amount is twelve hundred dollars."
  "B|Noted. Let's talk again on Thursday to catch up."
  "A|Sounds good, thanks and have a nice day."
  "B|Thanks, see you Thursday."
)

# make_dialogue OUTPUT NOISE_SEED "A|line" "B|line"…
make_dialogue() {
  local out="$1" seed="$2"
  shift 2
  local dir
  dir="$(mktemp -d "$tmp/dialogue.XXXX")"
  local concat_list="$dir/list.txt"
  : > "$concat_list"
  # 0.5 s of silence between turns, like a natural conversation.
  ffmpeg -nostdin -loglevel error -f lavfi -i anullsrc=r=22050:cl=mono -t 0.5 "$dir/pause.wav"
  local i=0 entry speaker text voice
  for entry in "$@"; do
    speaker="${entry%%|*}"
    text="${entry#*|}"
    voice="$voice_a"; [[ "$speaker" == "B" ]] && voice="$voice_b"
    [[ "${out%.*}" == *_en ]] && { voice="Daniel"; [[ "$speaker" == "B" ]] && voice="Samantha"; }
    say -v "$voice" -o "$dir/$i.aiff" "$text"
    ffmpeg -nostdin -loglevel error -i "$dir/$i.aiff" -ar 22050 -ac 1 "$dir/$i.wav"
    printf "file '%s'\nfile '%s'\n" "$dir/$i.wav" "$dir/pause.wav" >> "$concat_list"
    i=$((i + 1))
  done

  ffmpeg -nostdin -loglevel error -f concat -safe 0 -i "$concat_list" "$dir/dialogue.wav"
  # Mix in pink noise (street/office hum) ~25 dB below the voices, then encode as
  # 44.1 kHz mono AAC — what a phone voice recorder typically produces.
  ffmpeg -nostdin -loglevel error -y -i "$dir/dialogue.wav" \
    -f lavfi -i "anoisesrc=color=pink:amplitude=0.04:seed=$seed" \
    -filter_complex "[0:a][1:a]amix=inputs=2:duration=first:normalize=0[a]" -map "[a]" \
    -ar 44100 -ac 1 -c:a aac -b:a 64k "$out"

  echo "Written: $out ($(ffprobe -v error -show_entries format=duration -of csv=p=0 "$out") s)"
}

what="${1:-all}"
if [[ "$what" == "all" || "$what" == "dialogue" ]]; then
  make_dialogue tests/data/dialogue_fr.m4a 42 "${dialogue_lines[@]}"
fi
if [[ "$what" == "all" || "$what" == "vocabulary" ]]; then
  make_dialogue tests/data/vocabulary_fr.m4a 7 "${vocabulary_lines[@]}"
fi
if [[ "$what" == "all" || "$what" == "english" ]]; then
  # Same audio as a phone recording, then wrapped in a video: SayWhat must take
  # the sound track of a video file.
  make_dialogue "$tmp/dialogue_en.m4a" 11 "${english_lines[@]}"
  ffmpeg -nostdin -loglevel error -y -f lavfi -i color=c=black:s=320x180:r=5 \
    -i "$tmp/dialogue_en.m4a" -map 0:v -map 1:a -c:v libx264 -tune stillimage \
    -c:a copy -shortest tests/data/dialogue_en.mp4
  echo "Written: tests/data/dialogue_en.mp4"
fi
