"""The planted-facts test of the minutes, run through the whole chain on spoken meetings.

    python eval/speak_meetings.py VOICES_DIR --half unseen      (makes work/spoken/*.wav)
    python eval/minutes_audio_test.py [--half tuning|unseen] [--check-scorer]

For every work/spoken/ID.wav: the recogniser transcribes it, the word error rate is counted against
the script, the minutes are written from that transcript, and they are scored against the key.

Scoring differs from eval/minutes_test.py in one way, because recognised words differ from the
script: a minutes item counts for a key item if
  - its quote shares 4 or more words in a row with the key's anchor (a word of 4+ letters may differ
    slightly, as recognised spelling does), or
  - its quote was spoken during the key item's turn (by word times) and it shares 3 words in a row
    with the anchor, or at least half of the anchor's words.
Everything else (one item per key item, owner, deadline, rejected proposals, set aside, extra) is
the same code. --check-scorer applies this rule to the clean-text minutes saved in
results/minutes_test.json, to show how far the two rules agree on the same minutes.

Limits: synthetic speech, one speaker at a time, no noise or overlap, two child voices, Russian
read without stress marks. Real meetings are harder.
"""
import argparse
import json
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import minutes_test as T  # noqa: E402
import wer as W  # noqa: E402
from notes import minutes as M  # noqa: E402

SLACK_S = 0.3


def alike(a, b):
    if a == b:
        return True
    if min(len(a), len(b)) < 4 or any(c.isdigit() for c in a + b):
        return False
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.75


def loose_run(a, b):
    x, y = M.words_of(a), M.words_of(b)
    best, prev = 0, [0] * (len(y) + 1)
    for w in x:
        cur = [0] * (len(y) + 1)
        for k, v in enumerate(y, 1):
            if alike(w, v):
                cur[k] = prev[k - 1] + 1
                best = max(best, cur[k])
        prev = cur
    return best


def on_anchor(item, key):
    """The audio rule described at the top. Returns a number to rank matches by, or 0."""
    anchor, quote = M.words_of(key["anchor"]), M.words_of(item["quote"])
    n = loose_run(item["quote"], key["anchor"])
    if n >= 4:
        return n
    (a0, a1), (b0, b1) = item["span"], key["span"]
    if a0 <= b1 + SLACK_S and b0 <= a1 + SLACK_S:
        share = sum(1 for w in anchor if any(alike(w, q) for q in quote)) / max(1, len(anchor))
        if n >= min(3, len(anchor)) or share >= 0.5:
            return max(n, 1)
    return 0


def quote_span(item, segs):
    """When the item's quote was spoken, from the recogniser's word times."""
    words = [w for c in item.get("lines", [item["segment"]]) for w in segs[c].get("words", [])]
    flat = [(t, w["s"], w["e"]) for w in words for t in M.words_of(w["w"])]
    q = M.words_of(item["quote"])
    for k in range(len(flat) - len(q) + 1):
        if all(flat[k + j][0] == q[j] for j in range(len(q))):
            return flat[k][1], flat[k + len(q) - 1][2]
    lines = item.get("lines", [item["segment"]])
    return segs[lines[0]]["start"], segs[lines[-1]]["end"]


def score(meeting, minutes, spans, item_span):
    """T.score with the audio matching rule. `spans`: turn -> (start, end); `item_span`: item -> (start, end)."""
    keys = [{**k, "span": spans.get(k["turn"], (-9.0, -9.0))} for k in meeting["key"]]
    for group in ("items", "not_adopted"):
        for it in minutes.get(group, []):
            it["span"] = item_span(it)
    old = T.on_anchor
    T.on_anchor = on_anchor
    try:
        return T.score({**meeting, "key": keys}, minutes)
    finally:
        T.on_anchor = old
        for group in ("items", "not_adopted"):
            for it in minutes.get(group, []):
                it.pop("span", None)


def check_scorer(half=None):
    saved = json.loads((ROOT / "results" / "minutes_test.json").read_text(encoding="utf-8"))
    strict, loose = {}, {}
    for row in saved["rows"]:
        timing = ROOT / "work" / "spoken" / f"{row['id']}.json"
        if not timing.is_file() or (half and ("tuning" if "-1-" in row["id"] else "unseen") != half):
            continue
        meeting = json.loads((ROOT / "eval" / "meetings" / f"{row['id']}.json").read_text(encoding="utf-8"))
        spans = {t["turn"]: (t["start"], t["end"]) for t in json.loads(timing.read_text(encoding="utf-8"))["turns"]}

        def span(it):
            lines = [c for c in it.get("lines", [it["segment"]]) if c in spans]
            return (spans[lines[0]][0], spans[lines[-1]][1]) if lines else (-1.0, -1.0)
        drop = ("trap_examples", "wrongly_set_aside")
        T.add(strict, {k: v for k, v in T.score(meeting, row["minutes"]).items() if k not in drop})
        T.add(loose, {k: v for k, v in score(meeting, row["minutes"], spans, span).items() if k not in drop})
    if not strict:
        print("No spoken meetings in work/spoken: run eval/speak_meetings.py first.")
        return
    print("The same clean-text minutes, scored by both rules:")
    T.report({"text rule": strict, "audio rule": loose})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=M.DEFAULT_MODEL)
    ap.add_argument("--recogniser", default=str(ROOT / "models" / "ai-sage__GigaAM-Multilingual-large"))
    ap.add_argument("--half", choices=["tuning", "unseen"], help="only the meetings of one half")
    ap.add_argument("--check-scorer", action="store_true")
    a = ap.parse_args()
    if a.check_scorer:
        check_scorer(a.half)
        return
    from notes import transcribe as TR
    rec = TR.Recogniser(a.recogniser)
    rows, totals = [], {}
    for wav in sorted((ROOT / "work" / "spoken").glob("*.wav")):
        if a.half and ("tuning" if "-1-" in wav.stem else "unseen") != a.half:
            continue
        meeting = json.loads((ROOT / "eval" / "meetings" / f"{wav.stem}.json").read_text(encoding="utf-8"))
        timing = json.loads(wav.with_suffix(".json").read_text(encoding="utf-8"))
        spans = {t["turn"]: (t["start"], t["end"]) for t in timing["turns"]}
        result = rec.transcribe_file(str(wav))
        _, ref_words, errs = W.wer(" ".join(t["text"] for t in meeting["turns"]), " ".join(s["text"] for s in result["segments"]))
        t0 = time.perf_counter()
        minutes = M.make_minutes(result, "kk" if meeting["language"] == "kk" else "ru", a.model)
        segs = {s["id"]: s for s in result["segments"]}
        s = score(meeting, minutes, spans, lambda it: quote_span(it, segs))
        s["seconds"] = round(time.perf_counter() - t0, 1)
        s["words"], s["word_errors"] = ref_words, errs
        s["audio_s"], s["transcribe_s"] = result["duration_s"], result["transcribe_s"]
        half = "tuning" if "-1-" in meeting["id"] else "unseen"
        rows.append({"id": meeting["id"], "language": meeting["language"], "half": half, **s, "minutes": minutes,
                     "transcript": [{k: seg[k] for k in ("id", "start", "end", "text")} for seg in result["segments"]]})
        nums = {k: v for k, v in s.items() if k not in ("trap_examples", "wrongly_set_aside")}
        for group in (meeting["language"], half, "all"):
            T.add(totals.setdefault(group, {}), nums)
        print(meeting["id"], f"word errors {errs}/{ref_words} = {errs / max(1, ref_words):.1%}", {k: s[k] for k in ("found", "owner", "deadline", "trap_reported", "set_aside", "kept", "extra", "dropped_unsupported", "seconds")}, flush=True)
    name = f"minutes_audio_test.{a.half}.json" if a.half else "minutes_audio_test.json"
    (ROOT / "results" / name).write_text(json.dumps({"model": a.model, "recogniser": Path(a.recogniser).name, "meetings": len(rows),
                                                                          "totals": totals, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print()
    T.report(totals)
    for group, t in totals.items():
        print(f"{group:6} word error rate {t['word_errors'] / max(1, t['words']):.1%} ({t['word_errors']}/{t['words']}), "
              f"{t['audio_s']:.0f} s of audio transcribed in {t['transcribe_s']:.0f} s, minutes in {t['seconds']:.0f} s")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
