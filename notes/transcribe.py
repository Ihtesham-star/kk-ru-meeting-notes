"""Speech to text for long recordings in Kazakh, Russian and mixed speech.

    from notes.transcribe import Recogniser
    rec = Recogniser("models/ai-sage__GigaAM-Multilingual-large")
    result = rec.transcribe_file("meeting.mp3")

Steps: ffmpeg decodes any audio or video file to 16 kHz mono; Silero VAD (bundled with
faster-whisper) finds the stretches of speech; neighbouring stretches are joined into pieces of at
most MAX_PIECE_S seconds; GigaAM (CTC) transcribes each piece and gives a time for every word;
each piece's text is then cut into lines wherever the speaker pauses for LINE_GAP_S or longer, so a
change of speaker usually starts a new line.
Silence and music are never sent to the recogniser, so it cannot write text for them.
Nothing here uses the network.
"""
import importlib.util
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from faster_whisper.vad import VadOptions, get_speech_timestamps

SR = 16000
MAX_PIECE_S = 22.0        # GigaAM's own limit for one pass is 25 s
JOIN_GAP_S = 0.8          # speech stretches closer than this are read together
LINE_GAP_S = 0.45         # a pause this long between two words starts a new transcript line
PAD_S = 0.15              # audio kept on each side of a piece
MAX_HOURS = 6.0           # longer recordings are refused: the whole recording is held in memory


class AudioError(RuntimeError):
    pass


def load_audio(path):
    """Decode a media file to float32 mono at 16 kHz with ffmpeg."""
    if not Path(path).is_file():
        raise AudioError(f"file not found: {path}")
    try:                                                  # refuse very long files before decoding them
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                               capture_output=True, check=False, timeout=60)
        seconds = float(probe.stdout.decode("ascii", "replace").strip() or 0)
    except (FileNotFoundError, ValueError, subprocess.TimeoutExpired):
        seconds = 0.0                                     # unknown length: checked again after decoding
    if seconds > MAX_HOURS * 3600:
        raise AudioError(f"the recording is {seconds / 3600:.1f} hours long; the limit is {MAX_HOURS:g} hours, split it first")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn", "-f", "s16le", "-ac", "1",
           "-acodec", "pcm_s16le", "-ar", str(SR), "-"]
    try:
        p = subprocess.run(cmd, capture_output=True, check=False)
    except FileNotFoundError as e:
        raise AudioError("ffmpeg is not installed or not on PATH") from e
    if p.returncode != 0 or not p.stdout:
        raise AudioError("could not read audio from this file: " + p.stderr.decode("utf-8", "replace")[-300:].strip())
    audio = np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32)
    del p
    audio /= 32768.0
    if len(audio) > MAX_HOURS * 3600 * SR:
        raise AudioError(f"the recording is longer than {MAX_HOURS:g} hours; split it first")
    return audio


def speech_pieces(audio):
    """[(start_sample, end_sample)] covering the speech, each at most MAX_PIECE_S long."""
    opts = VadOptions(min_silence_duration_ms=500, max_speech_duration_s=MAX_PIECE_S - 2 * PAD_S - 0.5,
                      speech_pad_ms=int(PAD_S * 1000))
    spans = [(s["start"], s["end"]) for s in get_speech_timestamps(audio, opts)]
    pieces = []
    for s, e in spans:
        if pieces and s - pieces[-1][1] <= JOIN_GAP_S * SR and e - pieces[-1][0] <= MAX_PIECE_S * SR:
            pieces[-1] = (pieces[-1][0], e)
        else:
            pieces.append((s, e))
    out = []
    for s, e in pieces:                                   # safety: never hand over more than the limit
        while e - s > MAX_PIECE_S * SR:
            out.append((s, s + int(MAX_PIECE_S * SR)))
            s += int(MAX_PIECE_S * SR)
        if e - s >= int(0.2 * SR):
            out.append((s, e))
    return out


def lines_at_pauses(words, gap=LINE_GAP_S):
    """Cut a piece's timed words into lines at every pause of `gap` seconds or more."""
    lines = []
    for w in words:
        if lines and round(w["s"] - lines[-1][-1]["e"], 2) < gap:
            lines[-1].append(w)
        else:
            lines.append([w])
    return lines


class Recogniser:
    def __init__(self, model_dir, device=None):
        model_dir = Path(model_dir)
        code = model_dir / "modeling_gigaam.py"
        if not code.is_file():
            raise FileNotFoundError(f"{code} not found: download ai-sage/GigaAM-Multilingual (see README)")
        # The model ships its own loading code. It is loaded as a file, not through the transformers
        # auto-loader, which would demand pyannote (used by that code only for its own long-audio mode).
        spec = importlib.util.spec_from_file_location("modeling_gigaam", str(code))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["modeling_gigaam"] = mod
        spec.loader.exec_module(mod)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.asr = mod.GigaAMModel.from_pretrained(str(model_dir), local_files_only=True).to(self.device).eval().model
        self.name = model_dir.name

    @torch.inference_mode()
    def _piece(self, wave):
        wav = torch.from_numpy(wave).to(self.device).unsqueeze(0)
        length = torch.full([1], wav.shape[-1], device=self.device)
        enc, enc_len = self.asr.forward(wav, length)
        text, words = self.asr._decode(enc, enc_len, length, True)[0]
        return " ".join(text.split()), words or []

    def transcribe_audio(self, audio, progress=None):
        """audio: float32 mono 16 kHz. Returns dict with segments (start, end, text, words)."""
        t0 = time.perf_counter()
        pieces = speech_pieces(audio)
        segments = []
        for i, (s, e) in enumerate(pieces):
            text, words = self._piece(np.ascontiguousarray(audio[s:e]))
            off = s / SR
            timed = [{"w": w.text, "s": round(off + w.start, 2), "e": round(off + w.end, 2)} for w in words]
            for line in lines_at_pauses(timed) if text else []:
                segments.append({"id": len(segments), "start": line[0]["s"], "end": line[-1]["e"],
                                 "text": " ".join(w["w"] for w in line), "words": line})
            if text and not timed:                        # no word times: keep the piece as one line
                segments.append({"id": len(segments), "start": round(off, 2), "end": round(e / SR, 2), "text": text, "words": []})
            if progress:
                progress((i + 1) / max(1, len(pieces)))
        dur = len(audio) / SR
        took = time.perf_counter() - t0
        return {
            "duration_s": round(dur, 2),
            "speech_s": round(sum(e - s for s, e in pieces) / SR, 2),
            "transcribe_s": round(took, 2),
            "speed_x": round(dur / took, 1) if took > 0 else None,
            "recogniser": self.name,
            "segments": segments,
        }

    def transcribe_file(self, path, progress=None):
        return self.transcribe_audio(load_audio(path), progress)


def clock(seconds):
    seconds = int(seconds)
    h, m, s = seconds // 3600, seconds % 3600 // 60, seconds % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def as_text(result):
    return "\n".join(f"[{clock(s['start'])}] {s['text']}" for s in result["segments"])


def as_srt(result, max_chars=84, max_seconds=6.0, max_gap=0.6):
    """Subtitles cut from the word times: a new cue after about two lines of text, 6 s, or a pause."""
    def stamp(t):
        ms = int(round(t * 1000))
        return f"{ms // 3600000:02d}:{ms % 3600000 // 60000:02d}:{ms % 60000 // 1000:02d},{ms % 1000:03d}"

    cues, cur = [], []                                    # cues run across transcript lines
    for seg in result["segments"]:
        for w in seg.get("words") or [{"w": seg["text"], "s": seg["start"], "e": seg["end"]}]:
            if cur and (len(" ".join(x["w"] for x in cur)) + 1 + len(w["w"]) > max_chars
                        or w["e"] - cur[0]["s"] > max_seconds or w["s"] - cur[-1]["e"] > max_gap):
                cues.append(cur)
                cur = []
            cur.append(w)
    if cur:
        cues.append(cur)
    out = []
    for n, cue in enumerate(cues, 1):
        text, line1 = " ".join(x["w"] for x in cue), ""
        if len(text) > max_chars // 2:                    # two lines, broken near the middle
            parts = text.split(" ")
            while parts and len(line1) + len(parts[0]) < len(text) / 2:
                line1 += parts.pop(0) + " "
            text = line1.strip() + "\n" + " ".join(parts) if parts and line1 else text
        end = max(cue[-1]["e"], cue[0]["s"] + 0.3)
        out.append(f"{n}\n{stamp(cue[0]['s'])} --> {stamp(end)}\n{text}\n")
    return "\n".join(out)
