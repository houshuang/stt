#!/usr/bin/env python3
"""Local speech-to-text for Norwegian and English.

Every chunk is transcribed with Pianissimo (Parakeet fine-tuned on Norwegian).
Chunks whose text reads as English are transcribed again with Nordlyd 1.7B
told the language is English, which is clearly better on English names and
terms. Language is decided from Pianissimo's text, not from the audio: audio
language ID labels accented English as Norwegian, and Nordlyd told "nb" on
English speech translates it.

    stt transcribe FILE...      text (or --json) to stdout
    stt serve                   keep the models loaded behind 127.0.0.1:8778
    stt status

`transcribe` uses the running server when there is one, and otherwise loads
the models itself.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

SR = 16000
PORT = int(os.environ.get("STT_PORT", "8778"))
MODELS = Path(os.environ.get("STT_MODELS", Path.home() / ".local/share/stt/models"))
PIANISSIMO = "pianissimo-no-Q8_0.gguf"
NORDLYD = "nordlyd-asr-qwen17b-dec26preview-Q8_0.gguf"
VAD = "silero-vad-v6.2-F32.gguf"

MAX_CHUNK_S = 90.0   # Pianissimo runs out of GPU memory on hour-long input
MIN_CHUNK_S = 45.0
NO_SPEECH_PROB = 0.2  # below this everywhere, and almost no text: nothing was said
INTERACTIVE_S = 180  # shorter requests (dictation) go ahead of long files between chunks


class quiet_stderr:
    """ggml's Metal backend logs straight to fd 2, bypassing the library's log
    callback; silence it unless STT_DEBUG is set."""

    def __enter__(self):
        if os.environ.get("STT_DEBUG"):
            self.saved = None
            return
        sys.stderr.flush()
        self.saved = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)

    def __exit__(self, *exc):
        if self.saved is not None:
            os.dup2(self.saved, 2)
            os.close(self.saved)


def log(msg: str) -> None:
    print(f"[stt {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- audio

def load_audio(path: str | Path) -> np.ndarray:
    """Mono 16 kHz float32. 16 kHz mono 16-bit WAV is read directly (a WAV
    whose header sizes were never finalised is read to the end of the file);
    anything else goes through ffmpeg."""
    path = Path(path)
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path)) as w:
                if w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2:
                    raw = path.read_bytes()
                    off = raw.find(b"data") + 8
                    n = (len(raw) - off) // 2
                    return np.frombuffer(raw, dtype="<i2", count=n, offset=off).astype(np.float32) / 32768.0
        except (wave.Error, EOFError):
            pass
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype="<f4").copy()


# ---------------------------------------------------------------- language

EN_WORDS = set("""the and of to is that it you this what with was are but have not be they we so about
which would there like just think because know really their them then than been were from
how when where who can could should our your my me an or if do does did going very also
""".split())
NO_WORDS = set("""og det er ikke jeg på en som til har med av vi så men kan var han hun om et da også
bare veldig liksom altså eller nå hva når skal må den seg dette noe mye fra hvis kanskje
der her ut opp sier blir ble være vært hadde jo litt mer meg deg dem sin sitt sine
""".split())


def text_language(text: str) -> str:
    words = re.findall(r"[a-zæøå']+", text.lower())
    en = sum(w in EN_WORDS for w in words)
    no = sum(w in NO_WORDS for w in words)
    return "en" if en > no else "no"


# ---------------------------------------------------------------- engine

class Engine:
    def __init__(self, nordlyd: bool = True):
        t = time.time()
        with quiet_stderr():  # the library initialises ggml's Metal backend on import
            import transcribe_cpp as tc
            tc.set_log_callback(lambda level, text: level == 3 and sys.stderr.write(text))
            self._load(tc, nordlyd)
        log(f"models loaded in {time.time() - t:.1f}s (nordlyd={'yes' if nordlyd else 'no'})")

    def _load(self, tc, nordlyd: bool) -> None:
        self.vad_model = tc.Model(str(MODELS / VAD))  # must outlive its session
        self.vad = self.vad_model.vad_session()
        self.pian_model = tc.Model(str(MODELS / PIANISSIMO))
        self.pian = self.pian_model.session()
        self.nord_model = self.nord = None
        if nordlyd:
            self.nord_model = tc.Model(str(MODELS / NORDLYD))
            self.nord = self.nord_model.session()
        self.nord_vocab = bool(self.nord_model and self.nord_model.supports("vocabulary"))
        # One model call at a time. A long file takes the lock chunk by chunk
        # and waits while any short request is queued, so a dictation never
        # sits behind an hour-long recording.
        self.cond = threading.Condition()
        self.busy = False
        self.waiting_interactive = 0

    def _acquire(self, interactive: bool) -> None:
        with self.cond:
            if interactive:
                self.waiting_interactive += 1
            while self.busy or (not interactive and self.waiting_interactive):
                self.cond.wait()
            if interactive:
                self.waiting_interactive -= 1
            self.busy = True

    def _release(self) -> None:
        with self.cond:
            self.busy = False
            self.cond.notify_all()

    def _run(self, interactive: bool, fn):
        self._acquire(interactive)
        try:
            with quiet_stderr():
                return fn()
        finally:
            self._release()

    def chunks(self, pcm: np.ndarray) -> tuple[list[tuple[int, int]], float]:
        """Split the whole recording into consecutive chunks of at most
        MAX_CHUNK_S, cut at the quietest half second between MIN_CHUNK_S and
        MAX_CHUNK_S. No audio is dropped: Silero misses real speech (a read
        passage in a quiet room scored as silence for 80 s), so it only picks
        cut points. Also returns the highest speech probability seen."""
        res = self.vad.run(pcm)
        probs = np.asarray(res.probs, dtype=np.float32)
        frame = self.vad_model.vad_info.frame_samples
        peak = float(probs.max()) if len(probs) else 0.0
        win = max(1, int(0.5 * SR / frame))
        smooth = np.convolve(probs, np.ones(win) / win, mode="same") if len(probs) else probs
        out, start, n = [], 0, len(pcm)
        while n - start > MAX_CHUNK_S * SR:
            lo = (start + int(MIN_CHUNK_S * SR)) // frame
            hi = min(len(smooth), (start + int(MAX_CHUNK_S * SR)) // frame)
            cut = (lo + int(np.argmin(smooth[lo:hi]))) * frame if hi > lo else start + int(MAX_CHUNK_S * SR)
            out.append((start, cut))
            start = cut
        out.append((start, n))
        return out, peak

    def transcribe(self, pcm: np.ndarray, language: str = "auto", vocabulary: list[str] | None = None,
                   route: bool = True) -> dict:
        t0 = time.time()
        vocab = [v for v in (vocabulary or []) if v.strip()][:500] or None
        interactive = len(pcm) < INTERACTIVE_S * SR
        spans, vad_peak = self._run(interactive, lambda: self.chunks(pcm)) if len(pcm) else ([], 0.0)
        chunks = []
        for s, e in spans:
            piece = pcm[s:e]
            text = self._run(interactive, lambda: self.pian.run(piece, language="nb", vocabulary=vocab).text.strip())
            lang = language if language in ("en", "no") else text_language(text)
            engine = "pianissimo"
            if lang == "en" and route and self.nord is not None and text:
                text = self._run(interactive, lambda: self.nord.run(
                    piece, language="en", vocabulary=vocab if self.nord_vocab else None).text.strip())
                engine = "nordlyd"
            chunks.append({"start": round(s / SR, 2), "end": round(e / SR, 2),
                           "language": lang, "engine": engine, "text": text})
        texts = [c["text"] for c in chunks if c["text"]]
        # Pianissimo writes a stray word or number over room tone.
        if vad_peak < NO_SPEECH_PROB and len(" ".join(texts).split()) <= 3:
            texts = []
        langs = [c["language"] for c in chunks if c["text"]]
        return {
            "text": " ".join(texts),
            "language": max(set(langs), key=langs.count) if langs else None,
            "duration": round(len(pcm) / SR, 2),
            "vad_peak": round(vad_peak, 3),
            "no_speech": not texts,
            "elapsed": round(time.time() - t0, 2),
            "chunks": chunks,
        }


# ---------------------------------------------------------------- server

def serve(port: int, nordlyd: bool) -> None:
    engine = Engine(nordlyd=nordlyd)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True, "nordlyd": engine.nord is not None, "pid": os.getpid()})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/transcribe":
                return self._send(404, {"error": "not found"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                pcm = load_audio(req["path"])
                res = engine.transcribe(pcm, req.get("language", "auto"), req.get("vocabulary"),
                                        req.get("route", True))
                log(f"{Path(req['path']).name}: {res['duration']}s audio in {res['elapsed']}s, "
                    f"{len(res['chunks'])} chunks, {res['language']}")
                self._send(200, res)
            except Exception as exc:  # the caller keeps its audio and shows this
                log(f"error: {exc!r}")
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    log(f"listening on 127.0.0.1:{port}")
    server.serve_forever()


def server_up(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
            return json.load(r).get("ok", False)
    except OSError:
        return False


def via_server(port: int, path: Path, language: str, vocab: list[str] | None, route: bool) -> dict:
    data = json.dumps({"path": str(path.resolve()), "language": language,
                       "vocabulary": vocab, "route": route}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/transcribe", data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(json.load(e).get("error", str(e))) from None


# ---------------------------------------------------------------- cli

def read_vocab(args) -> list[str] | None:
    terms = list(args.vocabulary or [])
    if args.vocabulary_file:
        terms += [l.strip() for l in Path(args.vocabulary_file).read_text().splitlines() if l.strip()]
    return terms or None


def main() -> None:
    p = argparse.ArgumentParser(prog="stt", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("transcribe", help="transcribe audio files")
    t.add_argument("files", nargs="+", type=Path)
    t.add_argument("--json", action="store_true", help="one JSON object per file, with chunks")
    t.add_argument("-l", "--language", default="auto", choices=["auto", "no", "en"])
    t.add_argument("--vocabulary", action="append", help="a term to favour (repeatable)")
    t.add_argument("--vocabulary-file", help="terms to favour, one per line")
    t.add_argument("--no-route", action="store_true", help="Pianissimo only, even for English")
    t.add_argument("--local", action="store_true", help="load the models here, ignore the server")
    s = sub.add_parser("serve", help="keep the models loaded behind a local HTTP port")
    s.add_argument("--port", type=int, default=PORT)
    s.add_argument("--no-nordlyd", action="store_true")
    sub.add_parser("status")
    args = p.parse_args()

    if args.cmd == "serve":
        return serve(args.port, not args.no_nordlyd)
    if args.cmd == "status":
        print(f"models:  {MODELS}")
        for m in (PIANISSIMO, NORDLYD, VAD):
            print(f"  {'ok ' if (MODELS / m).exists() else 'MISSING'} {m}")
        print(f"server:  {'running' if server_up(PORT) else 'not running'} on 127.0.0.1:{PORT}")
        return

    vocab = read_vocab(args)
    use_server = not args.local and server_up(PORT)
    engine = None if use_server else Engine(nordlyd=not args.no_route)
    for f in args.files:
        if use_server:
            res = via_server(PORT, f, args.language, vocab, not args.no_route)
        else:
            res = engine.transcribe(load_audio(f), args.language, vocab, not args.no_route)
        if args.json:
            print(json.dumps({"file": str(f), **res}, ensure_ascii=False), flush=True)
        else:
            print(res["text"], flush=True)


if __name__ == "__main__":
    main()
