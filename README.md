# stt: local speech-to-text for Norwegian and English

Free, local replacement for Soniox, shared by Skrivned, Petrarca and batch scripts.

**Status (22 Dec 2026):** in use by Skrivned on the Mac. Petrarca on alif is the next step. The model choice and its measurements are in `~/src/research/local-asr/README.md`.

## How it transcribes
1. **Chunking:** the recording is cut into consecutive chunks of at most 30 s, at the quietest half second after 15 s (Silero VAD). No audio is dropped, because Silero labelled an 80 s read passage as silence. Silero only picks the cut points and estimates how much speech each chunk holds.
2. **Pianissimo** (KlangAI, Parakeet 0.6B fine-tuned on Norwegian) transcribes every chunk: about 98× real time on an M4 Pro.
   - **Check for missing text:** Pianissimo sometimes returns nothing for a stretch of clear speech. 37 s of conversation came back empty, while its two halves transcribed fine.
   - A chunk with fewer than 0.6 words per second of detected speech is retried in halves.
   - If it is still thin, Nordlyd transcribes it in the recording's main language, and its text is used when it has more words.
3. **English chunks go to Nordlyd 1.7B.** A chunk counts as English when its Pianissimo text has more English than Norwegian function words. Nordlyd (NbAiLab, Qwen3-ASR) is then told the language is English. On the Tana voice memos this cut disagreement from 7.2% to 3.4% and got names like Bildung, Fichte and Vygotsky right.
   - The language is read from the text, not the audio: audio language ID labelled a quarter of Stian's English as Norwegian.
   - Nordlyd told "Norwegian" on English speech translates it instead of transcribing.
4. **Silence:** a recording counts as silent only when Silero never passes 0.2 and the text is at most three words. Pianissimo writes a stray "20" over room tone.

Vocabulary terms are passed to both models.

## Use
```
stt transcribe memo.m4a                 # text to stdout
stt transcribe --json a.wav b.wav       # one JSON object per file, with chunks, languages and engines
stt transcribe --vocabulary-file terms.txt --language no talk.wav
stt status                              # models present, server running?
```

- **The server** (`stt serve`, launchd agent `com.stian.stt`, log `~/Library/Logs/stt.log`) keeps the models loaded on 127.0.0.1:8778.
  - `transcribe` uses it when it is running, and otherwise loads the models itself, which adds about 5 s.
  - Requests under 3 min (dictation) go ahead of long files between chunks, so a batch job never blocks Skrivned.
- **The HTTP API:**
  - `POST /transcribe` takes `{"path": "/abs/file.wav", "language": "auto|no|en", "vocabulary": [...]}`.
  - It returns `{text, language, duration, vad_peak, no_speech, elapsed, chunks: [{start, end, language, engine, text}]}`.
  - **While recording:** the same request with `"partial": true` transcribes the chunks of a growing WAV that later audio can't change, and returns `{live, chunks_done, new_chunks, transcribed, elapsed}`. Repeat it every few seconds.
    - The final request, with the same path, vocabulary and language, reuses those chunks (`early_chunks` counts them), so only the last 31 s or less is left to do.
    - Shorter chunks (6–15 s) saved under a second more, but raised disagreement on `en-adulted` from 5.1% to 7.6% (23 Dec 2026).
  - `GET /health` reports whether the server is up.
- **Audio input:** 16 kHz mono 16-bit WAV is read directly. This includes a WAV whose header was never finalised, such as one left by a crash. Any other format goes through ffmpeg.

## Setup
`./setup.sh` does the whole setup:
- clones transcribe.cpp v0.5.1 into `vendor/` and applies `skald-qwen3-lang.patch` (Qwen3-ASR language names, from icebit-no/skald);
- builds the shared library with Metal;
- makes `.venv` with the Python binding;
- downloads the three models to `~/.local/share/stt/models` (about 3 GB; override with `STT_MODELS`);
- links `~/.local/bin/stt`;
- loads the launchd agent.

## Speed (M4 Pro, server warm)
- **8 s dictation:** 0.8 s round trip.
- **45 s Norwegian:** 1.2 s.
- **220 s English:** 12.4 s after the recording ends, or 1.5 s when it was transcribed while recording (busy machine).
- **6.5 h of memos, mostly English, so mostly Nordlyd:** see the local-asr README.
- **Cold start (no server):** about 5 s to load the models, plus up to 15 s the first time Metal compiles its kernels after a rebuild.

## License
[MIT](LICENSE). `skald-qwen3-lang.patch` comes from [Skald](https://github.com/icebit-no/skald) and modifies [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp), both MIT: see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). The models `setup.sh` downloads have their own licences.
