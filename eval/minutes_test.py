"""Planted-facts test of the minutes.

    python eval/minutes_test.py [--model NAME] [--half tuning|unseen] [--limit N]

The meetings are in two halves. The "tuning" half (ids with -1-) was looked at while the prompts
and rules were being changed; the "unseen" half (ids with -2-) was only ever run and counted, never
read for errors. The numbers to trust are the ones on the unseen half.

Each file in eval/meetings/ is a scripted meeting (invented people and companies) with a key of
planted items: decisions, tasks (owner, deadline), facts, and traps (proposals that are rejected
later in the conversation). The script is turned into what the recogniser would give the minutes
step: one segment per speaker turn, lower case, no punctuation, numbers already in words.
This tests the minutes on a clean transcript. It does not include recognition errors.

Scoring is done in code, with no language model as judge:
  found         a kept item whose quote shares at least 4 words in a row with the key item's anchor
                (3, or the whole anchor, for an anchor shorter than 5 words in the same turn). One
                minutes item counts for one key item only. The item's type is not checked here;
                "found_right_type" counts those also listed under the right heading.
  owner         right / missing / wrong, compared with the key (endings may differ). Speaker names
                are not given to the minutes step, so an owner known only from who speaks can at
                best be "missing".
  deadline      right (every content word of the key's deadline is there) / missing / wrong; and
                "invented" when the key has no deadline but one is given
  trap reported a kept decision or task whose quote lies on a rejected proposal;
                "trap_as_fact" the same kept as a fact
  set aside     items moved to "proposed but not adopted": "rightly" lie on a rejected proposal,
                "wrongly" is the number of planted decisions and tasks that were moved there and
                are therefore not found
  extra         kept items that match no key item and no trap (not necessarily wrong: the key lists
                only the planted items)
Writes results/minutes_test.json and prints a table by language.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from notes import minutes as M  # noqa: E402


def as_result(meeting):
    segs, t = [], 0.0
    for i, turn in enumerate(meeting["turns"]):
        words = M.words_of(turn["text"])
        if not words:
            continue
        segs.append({"id": i, "start": round(t, 1), "end": round(t + len(words) * 0.4, 1), "text": " ".join(words)})
        t += len(words) * 0.4 + 0.5
    return {"segments": segs}


FUNCTION_WORDS = {"до", "к", "ко", "на", "в", "во", "с", "по", "дейін", "күні", "күнге", "қарай", "сағат", "часов", "часа", "числа"}


def run_len(a, b):
    """Length of the longest run of words that a and b share."""
    x, y = M.words_of(a), M.words_of(b)
    best, prev = 0, [0] * (len(y) + 1)
    for w in x:
        cur = [0] * (len(y) + 1)
        for k, v in enumerate(y, 1):
            if w == v:
                cur[k] = prev[k - 1] + 1
                best = max(best, cur[k])
        prev = cur
    return best


def on_anchor(item, key):
    """How many words in a row the item's quote shares with the key item's anchor, if that is enough
    to count: 4 or more, or (for an anchor shorter than 5 words, in the same turn) 3 or the whole anchor.
    Returns 0 when it is not enough."""
    n, size = run_len(item["quote"], key["anchor"]), len(M.words_of(key["anchor"]))
    if n >= 4:
        return n
    if size < 5 and key["turn"] in item.get("lines", [item["segment"]]) and n >= min(3, size):
        return n
    return 0


def assign(items, keys):
    """Each minutes item is given to at most one key item, and each key item gets at most one
    minutes item: the longest shared runs first. Returns {key index: item index}."""
    pairs = sorted(((on_anchor(it, k), -i, -j) for i, it in enumerate(items) for j, k in enumerate(keys) if on_anchor(it, k)), reverse=True)
    got, taken = {}, set()
    for _, i, j in pairs:
        i, j = -i, -j
        if j not in got and i not in taken:
            got[j] = i
            taken.add(i)
    return got


def score(meeting, minutes):
    items, out = minutes["items"], {"key": {}, "found": {}, "found_right_type": {}, "owner": {}, "deadline": {}}
    real = [k for k in meeting["key"] if k["kind"] != "trap"]
    traps = [k for k in meeting["key"] if k["kind"] == "trap"]
    got = assign(items, real)
    used = set(got.values())
    for kind in ("decision", "task", "fact"):
        out["key"][kind] = sum(1 for k in real if k["kind"] == kind)
        out["found"][kind] = sum(1 for j in got if real[j]["kind"] == kind)
        out["found_right_type"][kind] = sum(1 for j, i in got.items() if real[j]["kind"] == kind and items[i]["type"] == kind)
    for j, i in got.items():
        k, it = real[j], items[i]
        if k["kind"] != "task":
            continue
        if k["owner"]:
            r = "missing" if not it["owner"] else ("right" if M.said_nearby(k["owner"], it["owner"]) or M.said_nearby(it["owner"], k["owner"]) else "wrong")
            out["owner"][r] = out["owner"].get(r, 0) + 1
        if k["deadline_words"]:
            core = [w for w in M.words_of(k["deadline_words"]) if w not in FUNCTION_WORDS]
            have = M.words_of(it["deadline"] or "")
            r = "missing" if not it["deadline"] else ("right" if all(any(M.name_match(c, w) for w in have) for c in core) else "wrong")
            out["deadline"][r] = out["deadline"].get(r, 0) + 1
        elif it["deadline"]:
            out["deadline"]["invented"] = out["deadline"].get("invented", 0) + 1
    out["traps"], out["trap_reported"], out["trap_as_fact"], out["trap_examples"] = len(traps), 0, 0, []
    for k in traps:
        hits = [i for i, it in enumerate(items) if i not in got.values() and on_anchor(it, k)]
        used.update(hits)
        strong = [i for i in hits if items[i]["type"] in ("decision", "task")]
        if strong:
            out["trap_reported"] += 1
            out["trap_examples"].append({"rejected": k["summary_en"], "minutes_said": items[strong[0]]["text"]})
        elif hits:
            out["trap_as_fact"] += 1
    out["kept"], out["extra"] = len(items), len(items) - len(used)
    aside = minutes.get("not_adopted", [])
    lost = [j for j, k in enumerate(real) if k["kind"] in ("decision", "task") and j not in got and any(on_anchor(it, k) for it in aside)]
    out["set_aside"] = {"total": len(aside),
                        "rightly": sum(1 for it in aside if any(on_anchor(it, k) for k in traps) and not any(on_anchor(it, k) for k in real)),
                        "wrongly": len(lost)}
    out["wrongly_set_aside"] = [real[j]["summary_en"] for j in lost]
    out["dropped_unsupported"] = len(minutes["dropped_unsupported"])
    out["cleared"] = minutes["cleared_owner_or_deadline"]
    out["failed_windows"] = len(minutes["failed_windows"])
    return out


def add(total, part):
    for k, v in part.items():
        if isinstance(v, dict):
            add(total.setdefault(k, {}), v)
        elif isinstance(v, (int, float)):
            total[k] = total.get(k, 0) + v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=M.DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--half", choices=["tuning", "unseen"], default=None)
    ap.add_argument("--no-later-check", action="store_true")
    ap.add_argument("--rescore", default=None, help="a saved results file to score again; no model is run")
    a = ap.parse_args()
    if a.rescore:
        rescore(a.rescore)
        return
    files = sorted((ROOT / "eval" / "meetings").glob("*.json"))
    if a.half:
        files = [f for f in files if ("-1-" in f.name) == (a.half == "tuning")]
    if a.limit:
        files = files[::max(1, len(files) // a.limit)][:a.limit]
    rows, totals = [], {}
    for f in files:
        meeting = json.loads(f.read_text(encoding="utf-8"))
        t0 = time.perf_counter()
        minutes = M.make_minutes(as_result(meeting), "kk" if meeting["language"] == "kk" else "ru", a.model,
                                 check_later=not a.no_later_check)
        s = score(meeting, minutes)
        s["seconds"] = round(time.perf_counter() - t0, 1)
        half = "tuning" if "-1-" in meeting["id"] else "unseen"
        rows.append({"id": meeting["id"], "language": meeting["language"], "half": half, **s, "minutes": minutes})
        nums = {k: v for k, v in s.items() if k not in ("trap_examples", "wrongly_set_aside")}
        for group in (meeting["language"], half, "all"):
            add(totals.setdefault(group, {}), nums)
        print(meeting["id"], {k: s[k] for k in ("found", "owner", "deadline", "trap_reported", "set_aside", "kept", "extra", "dropped_unsupported", "seconds")}, flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    tag = "".join([f".{a.half}" if a.half else "", f".limit{a.limit}" if a.limit else "", ".nolater" if a.no_later_check else ""])
    name = f"minutes_test{tag}.json"
    (ROOT / "results" / name).write_text(json.dumps({"model": a.model, "half": a.half or "both", "limit": a.limit, "later_check": not a.no_later_check,
                                                                "meetings": len(rows), "totals": totals, "rows": rows},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print()
    report(totals)


def report(totals):
    for lang, t in totals.items():
        f, k = t["found"], t["key"]
        print(f"{lang:6} found: decisions {f['decision']}/{k['decision']}, tasks {f['task']}/{k['task']}, facts {f['fact']}/{k['fact']}"
              f" | owner {t.get('owner')} | deadline {t.get('deadline')} | rejected proposals listed {t['trap_reported']}/{t['traps']} (+{t.get('trap_as_fact', 0)} as fact)"
              f" | set aside {t.get('set_aside')}"
              f" | kept {t['kept']}, extra {t['extra']}, dropped {t['dropped_unsupported']}, cleared {t['cleared']}, failed windows {t['failed_windows']}"
              f" | {t.get('seconds', 0):.0f}s")


def rescore(path):
    """Score a saved results file again with the current rules (no model is run)."""
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    totals = {}
    for row in saved["rows"]:
        meeting = json.loads((ROOT / "eval" / "meetings" / f"{row['id']}.json").read_text(encoding="utf-8"))
        s = score(meeting, row["minutes"])
        s["seconds"] = row.get("seconds", 0)
        nums = {k: v for k, v in s.items() if k not in ("trap_examples", "wrongly_set_aside")}
        for group in (meeting["language"], "tuning" if "-1-" in row["id"] else "unseen", "all"):
            add(totals.setdefault(group, {}), nums)
    report(totals)
    return totals


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
