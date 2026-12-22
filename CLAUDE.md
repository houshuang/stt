# stt

Local speech-to-text shared by Skrivned (`~/src/skrivned`), Petrarca and batch scripts. README.md explains the pipeline; `~/src/research/local-asr/` holds the benchmark behind it (rerun `run_stt.py tana` and `score.py --set tana --nofill` there after changing chunking or routing).

- Callers depend on the JSON shape of `POST /transcribe` and `stt transcribe --json`; keep fields backwards compatible.
- Dictation latency matters: do not make short requests wait behind long ones (see `Engine._acquire`).
- After editing `stt.py`, restart the agent: `launchctl kickstart -k gui/$(id -u)/com.stian.stt`.
- Models live outside the repo in `~/.local/share/stt/models`; `vendor/` and `.venv/` are rebuilt by `setup.sh`.
