#!/bin/bash
# Entry point for ~/.local/bin/stt and the launchd agent.
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
export TRANSCRIBE_LIBRARY="$DIR/vendor/transcribe.cpp/build/src/libtranscribe.dylib"
exec "$DIR/.venv/bin/python" "$DIR/stt.py" "$@"
