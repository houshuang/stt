#!/bin/bash
# Build the engine, create the venv, fetch the models and install the
# `stt` command and its launchd agent. Safe to rerun.
set -euo pipefail
cd "$(dirname "$0")"
MODELS="${STT_MODELS:-$HOME/.local/share/stt/models}"

if [ ! -d vendor/transcribe.cpp ]; then
    git clone https://github.com/handy-computer/transcribe.cpp vendor/transcribe.cpp
    git -C vendor/transcribe.cpp checkout v0.5.1
    # Qwen3-ASR language names for Nordlyd (from icebit-no/skald).
    git -C vendor/transcribe.cpp apply "$PWD/skald-qwen3-lang.patch"
fi
if [ ! -f vendor/transcribe.cpp/build/src/libtranscribe.dylib ]; then
    cmake -S vendor/transcribe.cpp -B vendor/transcribe.cpp/build -DCMAKE_BUILD_TYPE=Release \
        -DTRANSCRIBE_BUILD_SHARED=ON -DTRANSCRIBE_BUILD_TESTS=OFF
    cmake --build vendor/transcribe.cpp/build -j
fi

[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -q numpy -e vendor/transcribe.cpp/bindings/python

mkdir -p "$MODELS"
fetch() { [ -f "$MODELS/$2" ] || curl -L --fail -o "$MODELS/$2" "https://huggingface.co/$1/resolve/main/$2"; }
fetch KlangAI/pianissimo-no-gguf pianissimo-no-Q8_0.gguf
fetch icebit-app/nordlyd-asr-qwen17b-dec26preview-gguf nordlyd-asr-qwen17b-dec26preview-Q8_0.gguf
fetch handy-computer/silero-vad-v6.2-gguf silero-vad-v6.2-F32.gguf

mkdir -p ~/.local/bin && ln -sf "$PWD/run-stt.sh" ~/.local/bin/stt
sed "s#\$HOME#$HOME#g" launchd/com.stian.stt.plist > ~/Library/LaunchAgents/com.stian.stt.plist
launchctl bootout "gui/$(id -u)/com.stian.stt" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" ~/Library/LaunchAgents/com.stian.stt.plist
echo "Installed. Check with: stt status"
