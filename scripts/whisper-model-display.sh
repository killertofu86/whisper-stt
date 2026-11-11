#!/bin/bash
set -euo pipefail

CONFIG_FILE="$HOME/.config/whisper-stt/config.ini"
LANGUAGE=$(awk -F ' *= *' '/^language = / { print $2; exit }' "$CONFIG_FILE")
PROVIDER=$(awk -F ' *= *' -v language="$LANGUAGE" '
    /^\[LanguageProviders\]$/ { in_section = 1; next }
    /^\[/ { in_section = 0 }
    in_section && $1 == language { print $2; exit }
' "$CONFIG_FILE")

if [ -z "$PROVIDER" ]; then
    PROVIDER=$(awk -F ' *= *' '
        /^\[Model\]$/ { in_model = 1; next }
        /^\[/ { in_model = 0 }
        in_model && $1 == "provider" { print $2; exit }
    ' "$CONFIG_FILE")
fi

case "$PROVIDER" in
    reazon_nemo) echo ' R' ;;
    kotoba) echo ' K' ;;
    qwen) echo ' Q' ;;
    whisper) echo ' W' ;;
    gemini) echo ' G' ;;
    *) echo ' ?' ;;
esac
