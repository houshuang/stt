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
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

SR = 16000
PORT = int(os.environ.get("STT_PORT", "8778"))
MODELS = Path(os.environ.get("STT_MODELS", Path.home() / ".local/share/stt/models"))
PIANISSIMO = "pianissimo-no-Q8_0.gguf"
NORDLYD = "nordlyd-asr-qwen17b-dec26preview-Q8_0.gguf"
VAD = "silero-vad-v6.2-F32.gguf"

MAX_CHUNK_S = 30.0   # Pianissimo drops whole stretches of speech in longer input
MIN_CHUNK_S = 15.0
MIN_WORDS_PER_SPEECH_S = 0.6
NO_SPEECH_PROB = 0.2  # below this everywhere, and almost no text: nothing was said
LIVE_MARGIN_S = 1.0  # audio that must follow a cut window before a growing recording is cut there
LIVE_SESSIONS = 4    # growing recordings remembered at once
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

def clean_vocab(vocabulary: list[str] | None) -> list[str] | None:
    return [v for v in (vocabulary or []) if v.strip()][:500] or None


class LiveSession:
    """The part of a still-growing recording that is already transcribed."""

    def __init__(self, key):
        self.key = key       # language, vocabulary and routing the chunks were made with
        self.lock = threading.Lock()
        self.pos = 0         # samples covered by `chunks`
        self.chunks: list[dict] = []
        self.vad_peak = 0.0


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
        self.live: OrderedDict[str, LiveSession] = OrderedDict()
        self.live_lock = threading.Lock()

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

    def chunks(self, pcm: np.ndarray) -> tuple[list[tuple[int, int, float]], float]:
        """Split the whole recording into consecutive chunks of at most
        MAX_CHUNK_S, cut at the quietest half second after MIN_CHUNK_S.

        No audio is dropped: Silero misses real speech (it scored an 80 s read
        passage in a quiet room as silence), so it only picks cut points and
        estimates how much speech each chunk holds. Returns (start, end,
        speech seconds) per chunk and the highest speech probability seen."""
        res = self.vad.run(pcm)
        probs = np.asarray(res.probs, dtype=np.float32)
        frame = self.vad_model.vad_info.frame_samples
        peak = float(probs.max()) if len(probs) else 0.0
        win = max(1, int(0.5 * SR / frame))
        smooth = np.convolve(probs, np.ones(win) / win, mode="same") if len(probs) else probs
        cuts, start, n = [], 0, len(pcm)
        while n - start > MAX_CHUNK_S * SR:
            lo = (start + int(MIN_CHUNK_S * SR)) // frame
            hi = min(len(smooth), (start + int(MAX_CHUNK_S * SR)) // frame)
            cut = (lo + int(np.argmin(smooth[lo:hi]))) * frame if hi > lo else start + int(MAX_CHUNK_S * SR)
            cuts.append((start, cut))
            start = cut
        cuts.append((start, n))
        speech = lambda s, e: float((probs[s // frame:e // frame] > 0.5).sum()) * frame / SR
        return [(s, e, speech(s, e)) for s, e in cuts], peak

    @staticmethod
    def _thin(text: str, speech_s: float) -> bool:
        """Pianissimo sometimes returns nothing, or a few words, for a stretch
        of clear speech (37 s of conversation came back empty; its two halves
        transcribed fine). Normal speech runs at 2-3 words a second."""
        return speech_s > 4 and len(text.split()) < MIN_WORDS_PER_SPEECH_S * speech_s

    def _pianissimo(self, piece: np.ndarray, speech_s: float, vocab, interactive: bool) -> str:
        text = self._run(interactive, lambda: self.pian.run(piece, language="nb", vocabulary=vocab).text.strip())
        if self._thin(text, speech_s) and len(piece) > 8 * SR:
            half = len(piece) // 2
            halves = [self._run(interactive, lambda p=p: self.pian.run(p, language="nb", vocabulary=vocab).text.strip())
                      for p in (piece[:half], piece[half:])]
            joined = " ".join(h for h in halves if h)
            if len(joined.split()) > len(text.split()):
                text = joined
        return text

    def _first_pass(self, pcm, spans, language, vocab, interactive, offset: int = 0) -> list[dict]:
        chunks = []
        for s, e, speech_s in spans:
            text = self._pianissimo(pcm[s:e], speech_s, vocab, interactive)
            chunks.append({"start": round((offset + s) / SR, 2), "end": round((offset + e) / SR, 2),
                           "speech": round(speech_s, 1),
                           "language": language if language in ("en", "no") else text_language(text),
                           "engine": "pianissimo", "text": text})
        return chunks

    def _nordlyd(self, c: dict, piece: np.ndarray, vocab, interactive: bool) -> None:
        lang = "en" if c["language"] == "en" else "nb"
        redo = self._run(interactive, lambda: self.nord.run(
            piece, language=lang, vocabulary=vocab if self.nord_vocab else None).text.strip())
        # English always goes to Nordlyd; a thin Norwegian chunk
        # only takes Nordlyd's text when it has more words.
        if c["language"] == "en" or len(redo.split()) > len(c["text"].split()):
            c["text"], c["engine"] = redo, "nordlyd"

    def _session(self, path: str, key, create: bool) -> LiveSession | None:
        with self.live_lock:
            session = self.live.get(path)
            if session is not None and session.key != key:
                session = None
            if session is None and create:
                session = self.live[path] = LiveSession(key)
                self.live.move_to_end(path)
                while len(self.live) > LIVE_SESSIONS:
                    self.live.popitem(last=False)
            return session

    def advance(self, path: str, pcm: np.ndarray, language: str = "auto",
                vocabulary: list[str] | None = None, route: bool = True) -> dict:
        """Transcribe the chunks of a growing recording that later audio can
        no longer change. `transcribe` with the same path picks them up."""
        t0 = time.time()
        vocab = clean_vocab(vocabulary)
        session = self._session(path, (language, tuple(vocab or ()), route), create=True)
        done = 0
        with session.lock:
            while len(pcm) - session.pos > (MAX_CHUNK_S + LIVE_MARGIN_S) * SR:
                rest = pcm[session.pos:session.pos + int((MAX_CHUNK_S + LIVE_MARGIN_S) * SR)]
                spans, peak = self._run(True, lambda: self.chunks(rest))
                span = spans[0]
                c = self._first_pass(rest, [span], language, vocab, True, session.pos)[0]
                # A thin chunk is settled at the end, in the recording's main language.
                if (self.nord is not None and route and c["language"] == "en" and c["text"]
                        and not self._thin(c["text"], span[2])):
                    self._nordlyd(c, rest[span[0]:span[1]], vocab, True)
                session.chunks.append(c)
                session.vad_peak = max(session.vad_peak, peak)
                session.pos += span[1]
                done += 1
            return {"live": True, "chunks_done": len(session.chunks), "new_chunks": done,
                    "transcribed": round(session.pos / SR, 2), "elapsed": round(time.time() - t0, 2)}

    def transcribe(self, pcm: np.ndarray, language: str = "auto", vocabulary: list[str] | None = None,
                   route: bool = True, path: str | None = None) -> dict:
        t0 = time.time()
        vocab = clean_vocab(vocabulary)
        session = self._session(path, (language, tuple(vocab or ()), route), create=False) if path else None
        chunks, pos, vad_peak = [], 0, 0.0
        if session is not None:
            with session.lock:  # waits for a chunk that is being transcribed right now
                if session.pos <= len(pcm):
                    chunks, pos, vad_peak = [dict(c) for c in session.chunks], session.pos, session.vad_peak
        early = len(chunks)
        rest = pcm[pos:]
        interactive = len(rest) < INTERACTIVE_S * SR
        spans, peak = self._run(interactive, lambda: self.chunks(rest)) if len(rest) else ([], 0.0)
        vad_peak = max(vad_peak, peak)
        chunks += self._first_pass(rest, spans, language, vocab, interactive, pos)

        langs = [c["language"] for c in chunks if c["text"]]
        main_lang = language if language in ("en", "no") else (max(set(langs), key=langs.count) if langs else "no")
        if self.nord is not None and route:
            for c in chunks:
                if c["engine"] == "nordlyd":
                    continue
                thin = self._thin(c["text"], c["speech"])
                if thin and not c["text"]:
                    c["language"] = main_lang
                if c["language"] == "en" and c["text"] or thin:
                    self._nordlyd(c, pcm[round(c["start"] * SR):round(c["end"] * SR)], vocab, interactive)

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
            "early_chunks": early,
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
                options = (req.get("language", "auto"), req.get("vocabulary"), req.get("route", True))
                if req.get("partial"):
                    res = engine.advance(req["path"], pcm, *options)
                    if res["new_chunks"]:
                        log(f"{Path(req['path']).name}: {res['transcribed']}s transcribed while recording, "
                            f"{res['new_chunks']} new chunks in {res['elapsed']}s")
                    return self._send(200, res)
                res = engine.transcribe(pcm, *options, path=req["path"])
                log(f"{Path(req['path']).name}: {res['duration']}s audio in {res['elapsed']}s, "
                    f"{len(res['chunks'])} chunks ({res['early_chunks']} early), {res['language']}")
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
