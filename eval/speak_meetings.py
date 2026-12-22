"""Speak the scripted meetings aloud, so the whole chain can be tested on audio.

    python eval/speak_meetings.py VOICES_DIR [--half unseen|tuning] [--only ID]

VOICES_DIR is a folder with two sherpa-onnx VITS voices that read letters directly:
    VOICES_DIR/russian/{model.onnx,tokens.txt}   and   VOICES_DIR/kazakh/{model.onnx,tokens.txt}
each with speaker 0 and speaker 1. The voices are not part of this project and are not copied.

For every meeting in eval/meetings/ it writes work/spoken/ID.wav (16 kHz mono) and ID.json with
the start and end time of every turn. Speakers get one of four voice settings (two voices, two
speeds) in order of first appearance. A turn is read by the Kazakh voice if the meeting is Kazakh,
or mixed and the turn has a Kazakh letter; otherwise by the Russian voice.

Limits to keep in mind when reading the results: this is synthetic speech, one speaker at a time,
no noise, no overlap, and the two voices used so far are child voices. Russian is read without
stress marks. Real meetings are harder.
"""
import argparse
import json
import re
import sys
import time
import unicodedata
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

ROOT = Path(__file__).resolve().parent.parent
OUT_SR = 16000
PAUSE_S = 0.45                      # between turns
MAX_PIECE = {"ru": 300, "kk": 200}  # longest stretch given to a voice at once
KAZAKH_LETTERS = set("әғқңөұүһі")
# (speaker id in the model, length scale: bigger is slower), by order of first appearance
SETTINGS = [(0, 1.25), (1, 1.05), (0, 1.1), (1, 1.2)]


def load_voice(folder):
    known = set()
    for line in (folder / "tokens.txt").read_text(encoding="utf-8").split("\n"):
        if line:
            known.add(" " if line.startswith(" ") else line.rsplit(" ", 1)[0])
    engines = {}

    def engine(scale):
        if scale not in engines:
            engines[scale] = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=str(folder / "model.onnx"), tokens=str(folder / "tokens.txt"),
                                                           noise_scale=0.5, noise_scale_w=0.333, length_scale=scale),
                num_threads=4)))
        return engines[scale]
    return known, engine


def pieces(text, max_len):
    out, cur = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        parts = [sentence] if len(sentence) <= max_len else re.split(r"(?<=[,;:—])\s+", sentence)
        for part in parts:
            for w in ([part] if len(part) <= max_len else part.split(" ")):
                if cur and len(cur) + 1 + len(w) > max_len:
                    out.append(cur)
                    cur = w
                else:
                    cur = f"{cur} {w}" if cur else w
    if cur.strip():
        out.append(cur)
    return [p.strip() for p in out if p.strip()]


def resample(y, sr):
    if sr == OUT_SR or not len(y):
        return y
    n = int(round(len(y) * OUT_SR / sr))
    return np.interp(np.linspace(0, len(y) - 1, n), np.arange(len(y)), y).astype(np.float32)


def say(voice, lang, sid, scale, text):
    known, engine = voice
    t = unicodedata.normalize("NFC", text).lower().replace("…", ".").replace("–", "—")
    t = re.sub(r"\s+", " ", "".join(c if c in known else " " for c in t)).strip()
    audio = []
    for p in pieces(t, MAX_PIECE[lang]):
        cfg = sherpa_onnx.GenerationConfig()
        cfg.sid = sid
        cfg.silence_scale = 1.0
        cfg.phoneme_codepoints = [[ord(c) for c in p]]      # these voices read letters, one id per letter
        g = engine(scale).generate(p, cfg)
        audio.append(resample(np.array(g.samples, dtype=np.float32), g.sample_rate))
        audio.append(np.zeros(int(OUT_SR * 0.2), dtype=np.float32))
    return np.concatenate(audio[:-1]) if audio else np.zeros(0, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("voices")
    ap.add_argument("--half", choices=["tuning", "unseen"], default=None)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    voices = {"ru": load_voice(Path(a.voices) / "russian"), "kk": load_voice(Path(a.voices) / "kazakh")}
    out = ROOT / "work" / "spoken"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((ROOT / "eval" / "meetings").glob("*.json"))
    if a.half:
        files = [f for f in files if ("-1-" in f.name) == (a.half == "tuning")]
    if a.only:
        files = [f for f in files if f.stem == a.only]
    for f in files:
        meeting = json.loads(f.read_text(encoding="utf-8"))
        t0 = time.perf_counter()
        who, chunks, turns, at = {}, [], [], 0.0
        for i, turn in enumerate(meeting["turns"]):
            sid, scale = SETTINGS[who.setdefault(turn["speaker"], len(who)) % len(SETTINGS)]
            lang = "ru"
            if meeting["language"] == "kk" or (meeting["language"] == "mixed" and KAZAKH_LETTERS & set(turn["text"].lower())):
                lang = "kk"
            y = say(voices[lang], lang, sid, scale, turn["text"])
            if not len(y):
                continue
            turns.append({"turn": i, "start": round(at, 2), "end": round(at + len(y) / OUT_SR, 2), "voice": lang})
            chunks += [y, np.zeros(int(OUT_SR * PAUSE_S), dtype=np.float32)]
            at += len(y) / OUT_SR + PAUSE_S
        pcm = (np.clip(np.concatenate(chunks), -1, 1) * 32767).astype(np.int16)
        with wave.open(str(out / f"{meeting['id']}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(OUT_SR)
            w.writeframes(pcm.tobytes())
        (out / f"{meeting['id']}.json").write_text(json.dumps({"id": meeting["id"], "seconds": round(at, 1), "turns": turns}, indent=1), encoding="utf-8")
        print(f"{meeting['id']}: {at:.0f} s of audio, {len(turns)} turns, made in {time.perf_counter() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
