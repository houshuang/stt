#!/bin/bash
# Entry point for ~/.local/bin/stt and the launchd agent.
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
LIB="$DIR/vendor/transcribe.cpp/build/src/libtranscribe"
if [ -f "$LIB.dylib" ]; then export TRANSCRIBE_LIBRARY="$LIB.dylib"; else export TRANSCRIBE_LIBRARY="$LIB.so"; fi
export STT_MODELS="${STT_MODELS:-$([ -d /srv/media/stt/models ] && echo /srv/media/stt/models || echo "$HOME/.local/share/stt/models")}"
exec "$DIR/.venv/bin/python" "$DIR/stt.py" "$@"
