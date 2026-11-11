#!/bin/bash
set -euo pipefail

CONFIG_FILE="$HOME/.config/whisper-stt/config.ini"
LANGUAGE=$(awk -F ' *= *' '/^language = / { print $2; exit }' "$CONFIG_FILE")

case "$LANGUAGE" in
    ja)
        CHOICES='reazon_nemo\nkotoba\nwhisper\nqwen\ngemini'
        PROMPT='Select Japanese ASR Provider'
        ;;
    *)
        CHOICES='whisper\nqwen\ngemini'
        PROMPT='Select Transcription Provider'
        ;;
esac

CHOICE=$(printf '%b\n' "$CHOICES" | rofi -dmenu -p "$PROMPT")
[ -z "$CHOICE" ] && exit 0

TMP_FILE=$(mktemp)
trap 'rm -f "$TMP_FILE"' EXIT
awk -F ' *= *' -v language="$LANGUAGE" -v choice="$CHOICE" '
    BEGIN { in_section = 0; section_found = 0; written = 0 }
    /^\[LanguageProviders\]$/ {
        in_section = 1
        section_found = 1
        print
        next
    }
    /^\[/ {
        if (in_section && !written) {
            print language " = " choice
            written = 1
        }
        in_section = 0
    }
    in_section && $1 == language {
        print language " = " choice
        written = 1
        next
    }
    { print }
    END {
        if (!section_found) {
            print ""
            print "[LanguageProviders]"
            print language " = " choice
        } else if (in_section && !written) {
            print language " = " choice
        }
    }
' "$CONFIG_FILE" > "$TMP_FILE"
mv "$TMP_FILE" "$CONFIG_FILE"

systemctl --user restart whisper-stt
notify-send 'Speech to Text' "$LANGUAGE provider changed to: $CHOICE"
