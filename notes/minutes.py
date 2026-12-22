"""Minutes from a transcript, with a checked quote behind every item.

    from notes.minutes import make_minutes
    m = make_minutes(result, language="ru")          # result from notes.transcribe

Method (plain code and direct model calls, no agent framework):
  1. The transcript is cut into windows of numbered segments.
  2. For each window a local language model (Ollama, JSON-schema output, temperature 0) lists
     decisions, tasks and key facts. Each item must give the segment number and the exact words
     it is based on, written before the item itself.
  3. Code checks every quote against the transcript: at least 5 of its words in a row, and at
     least 70% of the quote, must stand there unbroken and in order (a longer word may differ by
     a letter or two); a quote of 3 or 4 words must stand there whole and letter for letter.
     Only that run is shown as the quote. An item that fails is dropped. An owner or deadline
     whose words are not in the transcript near the quote is cleared.
  4. A second pass over the transcript lists proposals that a later line refuses or replaces,
     with a quote for the proposal and a quote for the refusal; code checks both quotes and their
     order. For a decision or task that rests on such a proposal the model is then asked one narrow
     question about that item and that reply. Only if it again says "refuses" or "replaces" is the
     item moved to a separate list, "proposed but not adopted", shown with the words that refused
     it. Nothing is deleted silently, and any doubt leaves the item in the minutes.
  5. A short summary is written from the kept items only.
The transcript itself is never rewritten by the model.

What the check does not cover: the wording of the item itself. A quote proves where an item comes
from, not that the model's sentence states it correctly, so each item is shown with its quote and
time for a person to check.
"""
import http.client
import json
import re
import unicodedata
import urllib.error
import urllib.request
from difflib import SequenceMatcher

OLLAMA = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "hf.co/mradermacher/Qwen3.5-9B-Kazakh-GGUF:Q8_0"
WINDOW_CHARS = 1200
MAX_ITEMS = 12            # per window; keeps the answer short enough to arrive whole
MIN_QUOTE_WORDS = 5
SHORT_QUOTE_WORDS = 3     # a quote this short must stand in the transcript whole and exactly
LATER_SEGMENTS = 8        # a refusal counts only this many lines or fewer after its proposal
LATER_WORDS = 100          # ... or with no more than this many words between them, when lines are short
SPAN_LINES = 2             # a quote may reach this many lines before or after the line the model named
NEAR_WORDS = 8             # words looked at on each side of an item for its owner and deadline (whole lines)
NEAR_LINES = 3             # ... on at most this many lines per side
MAX_REFUSALS = 6          # per window
QUOTE_MIN_SHARE = 0.7     # of the quote must stand in the transcript as one unbroken run
LANG = {"ru": "Russian", "kk": "Kazakh"}
LABELS = {
    "ru": {"title": "Протокол", "summary": "Кратко", "decision": "Решения", "task": "Задачи", "fact": "Важные факты",
           "owner": "ответственный", "due": "срок", "none": "не найдено", "quote": "цитата",
           "not_adopted": "Предложено, но не принято", "because": "далее сказано",
           "later_failed": "Проверка на отклонённые предложения не завершена: часть решений могла быть отменена позже.",
           "ai": "Создано автоматически языковой моделью по распознанной записи. Проверьте по цитатам и времени перед использованием."},
    "kk": {"title": "Хаттама", "summary": "Қысқаша", "decision": "Шешімдер", "task": "Тапсырмалар", "fact": "Маңызды деректер",
           "owner": "жауапты", "due": "мерзімі", "none": "табылмады", "quote": "дәйексөз",
           "not_adopted": "Ұсынылған, бірақ қабылданбаған", "because": "кейін айтылғаны",
           "later_failed": "Қабылданбаған ұсыныстарды тексеру аяқталмады: кейбір шешімдер кейін өзгертілген болуы мүмкін.",
           "ai": "Танылған жазба бойынша тілдік модель автоматты түрде жасаған. Қолданар алдында дәйексөздер мен уақыт бойынша тексеріңіз."},
}

# Ollama makes the model write the fields in alphabetical order of their names, whatever order the
# schema lists them in. The letters in front fix the order: evidence first, conclusion after.
# The sentence comes last on purpose: with another field after it, this model went on adding words
# to the sentence until the answer ran out (measured: 9 of 9 items, against 0 of 15 with it last).
ITEMS_SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "maxItems": MAX_ITEMS, "items": {
        "type": "object",
        "properties": {
            "a_segment": {"type": "integer"},
            "b_quote": {"type": "string", "maxLength": 300},
            "c_type": {"type": "string", "enum": ["decision", "task", "fact"]},
            "d_owner": {"type": ["string", "null"]},
            "e_deadline": {"type": ["string", "null"]},
            "f_sentence": {"type": "string", "maxLength": 240},
        },
        "required": ["a_segment", "b_quote", "c_type", "d_owner", "e_deadline", "f_sentence"]}}},
    "required": ["items"],
}
REFUSALS_SCHEMA = {
    "type": "object",
    "properties": {"refusals": {"type": "array", "maxItems": MAX_REFUSALS, "items": {
        "type": "object",
        "properties": {
            "a_proposal_segment": {"type": "integer"},
            "b_proposal_quote": {"type": "string", "maxLength": 300},
            "c_refusal_segment": {"type": "integer"},
            "d_refusal_quote": {"type": "string", "maxLength": 300},
        },
        "required": ["a_proposal_segment", "b_proposal_quote", "c_refusal_segment", "d_refusal_quote"]}}},
    "required": ["refusals"],
}
CONFIRM_SCHEMA = {"type": "object", "properties": {"reply_means": {"type": "string", "enum": ["accepts", "refuses", "replaces", "other"]}},
                  "required": ["reply_means"]}
SUMMARY_SCHEMA = {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}

EXTRACT_PROMPT = """You read part of a transcript of a recorded meeting, call or lesson. The speech is Kazakh, Russian or both mixed. It was produced by speech recognition: no punctuation, numbers written as words, some wrong words.
Each line is: [segment number] text.

List everything a reader of the minutes needs:
- "decision": something the participants decided or agreed. A proposal that someone refuses, withdraws or replaces later in this part is not a decision: list only what was finally agreed.
- "task": something a person must do or promises to do.
- "fact": a number, amount, quantity, date, time, place or reason that someone states. List each one, also when it seems minor.

Rules:
1. For each item first give "a_segment" (the number in brackets) and "b_quote": 3 to 25 words in a row copied from that line, letter for letter, with no word added, removed, translated or corrected.
2. Then "c_type".
3. "d_owner" and "e_deadline": who must do it and by when, only if said in the transcript. Copy the words exactly as they stand there (for example "айдар", "до пятницы", "пятнадцатого марта"), or null if not said. Never guess and do not turn words into digits here.
4. Last, "f_sentence": the item as one clear sentence in <<LANGUAGE>>.
5. Small talk, greetings and opinions are not items. One item per point: do not repeat a point. Give at most <<MAX>> items. If the part has nothing to list, return an empty list.
6. Do not add anything that is not in the transcript.

Transcript part:
<<WINDOW>>"""

REFUSALS_PROMPT = """You read part of a transcript of a recorded meeting or call. The speech is Kazakh, Russian or both mixed. It was produced by speech recognition: no punctuation, numbers written as words.
Each line is: [segment number] text.

Find every proposal, plan or promise that does NOT stand at the end: a later line refuses it, says it cannot be done, withdraws it, or replaces it with a different choice (another person, another date, another amount, another plan).

For each one give:
- "a_proposal_segment" and "b_proposal_quote": the line where it was proposed and 3 to 20 words in a row copied from that line, letter for letter.
- "c_refusal_segment" and "d_refusal_quote": the later line that refuses or replaces it and 3 to 20 words in a row copied from that line, letter for letter.

Rules:
1. The refusal must be about that same proposal, and must come after it.
2. A proposal that is accepted, or only discussed, questioned or made more exact, is not listed.
3. Most parts have none, one or two. If there is none, return an empty list. Do not guess.

Transcript part:
<<WINDOW>>"""

CONFIRM_PROMPT = """Lines from a transcript of a recorded meeting or call (Kazakh, Russian or both mixed; from speech recognition, no punctuation).

<<LINES>>

From line [<<A>>] the minutes recorded this <<TYPE>>: "<<TEXT>>"
It rests on these words of line [<<A>>]: "<<QUOTE>>"
In line [<<B>>] someone says: "<<REPLY>>"

What does line [<<B>>] do to that <<TYPE>>?
- "accepts": agrees with it, confirms it, or adds a detail to it.
- "refuses": says no to it, or says it cannot be done.
- "replaces": chooses something different instead of it (another person, date, amount or plan).
- "other": it is about something else."""

SUMMARY_PROMPT = """Below are the checked items from one recorded meeting, call or lesson. Write a summary of 2 to 5 sentences in <<LANGUAGE>>, using only these items. Do not add names, numbers or conclusions that are not in them.

Items:
<<ITEMS>>"""


class ModelError(RuntimeError):
    pass


def fill(template, **values):
    """Put values into <<NAME>> slots. Braces in the transcript text are left alone."""
    for k, v in values.items():
        template = template.replace(f"<<{k}>>", str(v))
    return template


def salvage(text):
    """The items that arrived complete from an answer that was cut off before its end."""
    start = text.find("[", text.find('"items"')) if '"items"' in text else -1
    if start < 0:
        return None
    dec, pos, items = json.JSONDecoder(), start + 1, []
    while pos < len(text):
        while pos < len(text) and text[pos] in " \t\r\n,":
            pos += 1
        if pos >= len(text) or text[pos] != "{":
            break
        try:
            obj, pos = dec.raw_decode(text, pos)
        except json.JSONDecodeError:
            break
        items.append(obj)
    return {"items": items} if items else None


def chat(model, prompt, schema, num_predict, num_ctx=16384, timeout=600):
    body = {"model": model, "stream": False, "think": False, "format": schema, "keep_alive": "10m",
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "seed": 0, "num_ctx": num_ctx, "num_predict": num_predict}}
    attempt = 0
    while attempt < 2:
        attempt += 1
        req = urllib.request.Request(OLLAMA, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
        content = ""
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                reply = json.loads(r.read().decode("utf-8"))
            content = reply["message"]["content"]
            return json.loads(content)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            if "think" in body and e.code == 400 and "think" in detail.lower():
                body.pop("think")                          # a model without a thinking switch
                attempt -= 1                               # this try does not count
                continue
            raise ModelError(f"language model error {e.code}: {detail[:200]}") from e
        except urllib.error.URLError as e:
            raise ModelError("cannot reach Ollama at localhost:11434; is it running?") from e
        except (TimeoutError, http.client.HTTPException, ConnectionError) as e:
            if attempt == 2:
                raise ModelError(f"the language model did not answer in time ({type(e).__name__})") from e
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            saved = salvage(content) if isinstance(content, str) else None
            if saved is not None:
                return saved                               # answer cut off: keep the items that arrived whole
            if attempt == 2:
                raise ModelError("the language model did not return valid JSON") from e
            body["options"]["temperature"] = 0.3                # at temperature 0 the same request fails the same way
            body["options"]["seed"] = 1
    raise ModelError("the language model did not answer")


def words_of(text):
    t = unicodedata.normalize("NFC", text).lower().replace("ё", "е")
    return re.sub(r"[^0-9a-zа-яәғқңөұүһі\s]", " ", t).split()


def quote_words(quote):
    """Words of a quote given by the model, without any "[12]" line markers it copied along."""
    return words_of(re.sub(r"\[\s*\d+\s*\]", " ", quote))


def same_word(a, b):
    """Equal, or a long word with one letter of recognition spelling different.

    The allowance is narrow on purpose: the words must start with the same three letters and differ
    in length by one letter at most, so a negation ("готов" / "неготов", "барады" / "бармайды") or
    another numeral never counts as the same word.
    """
    if a == b:
        return True
    if min(len(a), len(b)) < 6 or abs(len(a) - len(b)) > 1 or a[:3] != b[:3]:
        return False
    if any(c.isdigit() for c in a + b):
        return False
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.85


def quote_run(quote, source):
    """Longest run of the quote's words that stands in the source unbroken and in order.

    Returns (share of the quote covered, the run as it stands in the source). The run is what gets
    shown as the quote, so the minutes never display words that are not in the transcript.
    A quote of 3 or 4 words is compared letter for letter, with no allowance for spelling.
    """
    q, s = quote_words(quote), words_of(source)
    if len(q) < SHORT_QUOTE_WORDS or not s:
        return 0.0, ""
    same = same_word if len(q) >= MIN_QUOTE_WORDS else (lambda a, b: a == b)
    best, at = 0, 0
    prev = [0] * (len(s) + 1)
    for a in q:                                             # longest common run, word by word
        cur = [0] * (len(s) + 1)
        for k, b in enumerate(s, 1):
            if same(a, b):
                cur[k] = prev[k - 1] + 1
                if cur[k] > best:
                    best, at = cur[k], k
        prev = cur
    return best / len(q), " ".join(s[at - best:at])


def supported(quote, share, run):
    """The rule for accepting a quote, given what quote_run found for it."""
    asked = len(quote_words(quote))
    if asked < MIN_QUOTE_WORDS:                             # short quote: all of it, exactly
        return asked >= SHORT_QUOTE_WORDS and share == 1.0
    return len(run.split()) >= MIN_QUOTE_WORDS and share >= QUOTE_MIN_SHARE


def quote_match(quote, source):
    """True if the quote is in the source: an unbroken run of at least MIN_QUOTE_WORDS words covering
    at least QUOTE_MIN_SHARE of the quote, or a 3-4 word quote standing there whole and exactly.
    One changed, added or missing word in a short quote fails."""
    share, run = quote_run(quote, source)
    return supported(quote, share, run)


def locate(quote, sid, segs, order, place, span=SPAN_LINES):
    """Find a quote on line `sid` or on a stretch of neighbouring lines that includes it.

    Transcript lines are cut at pauses, so one sentence can lie on several short lines. The stretch
    reaches at most `span` lines before and after `sid`; the shortest stretch that supports the quote
    wins. Returns (share, run, lines): `lines` are the lines the run stands on.
    """
    p = place[sid]
    best, run = quote_run(quote, segs[sid]["text"])
    lines = [sid]
    if best == 1.0:
        return best, run, lines
    for width in range(2, 2 * span + 2):
        for lo in range(max(0, p - span, p - width + 1), p + 1):
            hi = lo + width - 1
            if hi > min(len(order) - 1, p + span):
                continue
            ids = order[lo:hi + 1]
            score, r2 = quote_run(quote, " ".join(segs[c]["text"] for c in ids))
            if score > best:
                best, run, lines = score, r2, ids
        if supported(quote, best, run):
            break
    stands = lambda ids: len(ids) > 0 and f" {run} " in " " + " ".join(" ".join(words_of(segs[c]["text"])) for c in ids) + " "
    while len(lines) > 1 and run:                           # keep only the lines the run stands on
        if stands(lines[1:]):
            lines = lines[1:]
        elif stands(lines[:-1]):
            lines = lines[:-1]
        else:
            break
    return best, run, lines


def near_text(lines, segs, order, place):
    """The item's lines with NEAR_WORDS words of whole lines before and after (at most NEAR_LINES each)."""
    ids = list(lines)
    for step in (-1, 1):
        p, got, n = place[lines[0 if step < 0 else -1]] + step, 0, 0
        while 0 <= p < len(order) and got < NEAR_WORDS and n < NEAR_LINES:
            ids.insert(0, order[p]) if step < 0 else ids.append(order[p])
            got += len(words_of(segs[order[p]]["text"]))
            p, n = p + step, n + 1
    return " ".join(segs[c]["text"] for c in ids)


def name_match(value_word, source_word):
    """The same word in another grammatical form.

    Words of 1-2 letters and numbers in digits must be equal. For a word of 3-4 letters the whole
    shorter word must start the other one, which may be up to 3 letters longer. Longer words may
    also differ in their last letter, and in length by up to 4 (Kazakh endings are long).
    """
    short = min(len(value_word), len(source_word))
    if short < 3 or any(c.isdigit() for c in value_word + source_word):
        return value_word == source_word
    gap = abs(len(value_word) - len(source_word))
    shared = 0
    for a, b in zip(value_word, source_word):
        if a != b:
            break
        shared += 1
    if short <= 4:
        return shared == short and gap <= 3
    return shared >= short - 1 and gap <= 4


def said_nearby(value, source):
    """True if every word of an owner or deadline stands in the source (endings may differ)."""
    need, have = words_of(value), words_of(source)
    return bool(need) and all(any(name_match(w, h) for h in have) for w in need)


def clean(value):
    return " ".join(value.split()) if isinstance(value, str) else ""


def windows(segments, overlap=0, budget=None):
    """Lines "[id] text" in groups of about `budget` characters (WINDOW_CHARS by default).

    Without `overlap` only a short last line is repeated at the start of the next group. With it, the
    last `overlap` lines are repeated, and more while they hold fewer than LATER_WORDS words, as long
    as they fill no more than half of a group; one line is always repeated. (The refusal pass needs a proposal and its answer in the same group. With
    very long lines fewer than `overlap` lines fit, and a refusal further away than that is missed.)
    """
    budget = budget or WINDOW_CHARS
    out, cur, size, carried = [], [], 0, 0
    for s in segments:
        line = f"[{s['id']}] {s['text']}"
        if size + len(line) > budget and len(cur) > carried:            # at least one new line per group
            out.append(cur)
            if overlap:
                keep = cur[-1:]
                for x in reversed(cur[:-1]):               # `overlap` lines, or more while they are short
                    if sum(len(k) + 1 for k in keep) + len(x) > budget // 2:
                        break
                    if len(keep) >= overlap and sum(len(k.split()) - 1 for k in keep) >= LATER_WORDS:
                        break
                    keep.insert(0, x)
            else:
                keep = cur[-1:] if len(cur[-1]) <= budget // 4 else []
            cur, size, carried = list(keep), sum(len(x) + 1 for x in keep), len(keep)
        cur.append(line)
        size += len(line) + 1
    if len(cur) > carried or not out:
        out.append(cur)
    return [w for w in out if w]


def fatal(error):
    """An error that will repeat for every request: Ollama is not there, or it refuses the model."""
    return "reach Ollama" in str(error) or "language model error" in str(error)


def extract(model, language, win, failed, n):
    """Items for one window. A window whose answer cannot be read is cut in two and each half tried
    once; what still fails is recorded as one entry in `failed`. Errors that would repeat are raised."""
    def ask(lines):
        reply = chat(model, fill(EXTRACT_PROMPT, LANGUAGE=LANG[language], MAX=MAX_ITEMS, WINDOW="\n".join(lines)),
                     ITEMS_SCHEMA, 3200)
        raw = reply.get("items") if isinstance(reply, dict) else None
        return [it for it in raw if isinstance(it, dict)] if isinstance(raw, list) else []
    try:
        return ask(win)
    except ModelError as e:
        if fatal(e):
            raise
        first = str(e)
    if len(win) < 4:
        failed.append({"window": n, "error": first})
        return []
    items, lost = [], 0
    for part in (win[:len(win) // 2], win[len(win) // 2:]):
        try:
            items += ask(part)
        except ModelError as e:
            if fatal(e):
                raise
            lost += 1
    if lost:
        failed.append({"window": n, "error": first, "lost": "all" if lost == 2 else "half"})
    return items


def shares_run(a, b, n):
    x, y = words_of(a), words_of(b)
    grams = {tuple(y[k:k + n]) for k in range(len(y) - n + 1)}
    return any(tuple(x[k:k + n]) in grams for k in range(len(x) - n + 1))


def find_refusals(model, segments, failed):
    """Candidate pairs: a proposal and a later line that refuses or replaces it, both quotes checked.

    Returns a list of {"segment", "quote", "by": {"segment", "quote", "time"}}. A pair is kept only
    if the proposal's words stand in its line and the refusal's words stand in a later line no more
    than LATER_SEGMENTS lines (or LATER_WORDS words) after it; either quote may run over into a
    neighbouring line. These are candidates only: make_minutes asks a second,
    narrow question about each item before moving it.
    """
    segs = {s["id"]: s for s in segments}
    order = [s["id"] for s in segments]
    place = {sid: n for n, sid in enumerate(order)}
    upto = [0]                                              # words before each line
    for sid in order:
        upto.append(upto[-1] + len(words_of(segs[sid]["text"])))
    found, seen = [], set()
    for n, win in enumerate(windows(segments, overlap=LATER_SEGMENTS, budget=2 * WINDOW_CHARS)):
        try:
            reply = chat(model, fill(REFUSALS_PROMPT, WINDOW="\n".join(win)), REFUSALS_SCHEMA, 1500)
        except ModelError as e:
            if fatal(e):
                raise
            failed.append({"window": f"refusals {n}", "error": str(e)})
            continue
        raw = reply.get("refusals") if isinstance(reply, dict) else None
        for r in raw if isinstance(raw, list) else []:
            if not isinstance(r, dict):
                continue
            a, b = r.get("a_proposal_segment"), r.get("c_refusal_segment")
            if not all(isinstance(x, int) and not isinstance(x, bool) and x in segs for x in (a, b)):
                continue
            pq, rq = clean(r.get("b_proposal_quote")), clean(r.get("d_refusal_quote"))
            p_share, p_run, p_lines = locate(pq, a, segs, order, place, span=1)
            r_share, r_run, r_lines = locate(rq, b, segs, order, place, span=1)
            if not (supported(pq, p_share, p_run) and supported(rq, r_share, r_run)):
                continue
            a, b = p_lines[0], r_lines[0]                   # where the words really stand
            apart = place[b] - place[p_lines[-1]]
            if apart <= 0 or (apart > LATER_SEGMENTS and upto[place[b]] - upto[place[p_lines[-1]] + 1] > LATER_WORDS):
                continue
            if (a, b, p_run) in seen:
                continue
            seen.add((a, b, p_run))
            found.append({"segment": a, "lines": p_lines, "quote": p_run,
                          "by": {"segment": b, "quote": r_run, "time": segs[b]["start"]}})
    return found


def refusal_candidates(item, refusals, segs, place):
    """Refusals that may cover this decision or task. The refused proposal stands on the item's lines
    or right beside them, and either the two quotes share 3 words in a row, or the item's lines and
    the proposal's lines together are one short stretch (12 words or fewer) that holds a single point.
    The model is asked about each before anything is moved."""
    out = []
    lo, hi = place[item["lines"][0]], place[item["lines"][-1]]
    for r in refusals:
        r_lo, r_hi = place[r["lines"][0]], place[r["lines"][-1]]
        if r_lo > hi + 1 or r_hi < lo - 1:
            continue
        together = {c for c in item["lines"] + r["lines"]}
        short = sum(len(words_of(segs[c]["text"])) for c in together) <= 12
        if shares_run(item["quote"], r["quote"], 3) or short:
            out.append(r["by"])
    return out


def confirmed(model, item, by, segments, place):
    """The narrow second question: does line `by` refuse or replace this very item?"""
    a, b = item["lines"][0], by["segment"]
    between = [s for s in segments if place[a] <= place[s["id"]] <= place[b]]
    verdict = chat(model, fill(CONFIRM_PROMPT, LINES="\n".join(f"[{s['id']}] {s['text']}" for s in between),
                               A=a, B=b, TYPE=item["type"], TEXT=item["text"], QUOTE=item["quote"], REPLY=by["quote"]),
                   CONFIRM_SCHEMA, 40)
    return isinstance(verdict, dict) and verdict.get("reply_means") in ("refuses", "replaces")


def make_minutes(result, language="ru", model=DEFAULT_MODEL, progress=None, check_later=True):
    if language not in LANG:
        raise ValueError("language must be 'ru' or 'kk'")
    segments = result["segments"]
    segs = {s["id"]: s for s in segments}
    order = [s["id"] for s in segments]
    place = {sid: n for n, sid in enumerate(order)}
    kept, dropped, cleared, failed, seen = [], [], 0, [], set()
    wins = windows(segments)
    for n, win in enumerate(wins):
        try:
            raw = extract(model, language, win, failed, n)
        except ModelError as e:
            if n == 0:
                raise                                       # nothing will work; say why at once
            failed.append({"window": n, "error": str(e), "lost": "all"})
            raw = []
        for it in raw:
            sid, quote, text = it.get("a_segment"), clean(it.get("b_quote")), clean(it.get("f_sentence"))
            kind = it.get("c_type")
            if not text or kind not in ("decision", "task", "fact"):
                continue
            if not isinstance(sid, int) or isinstance(sid, bool) or sid not in segs:
                dropped.append({"text": text, "quote": quote, "segment": None, "match": 0.0})
                continue
            best, run, lines = locate(quote, sid, segs, order, place)
            if not supported(quote, best, run):
                dropped.append({"text": text, "quote": quote, "segment": sid, "match": round(best, 2)})
                continue
            quote, first = run, lines[0]                    # show the words as they stand in the transcript
            key = (kind, first, " ".join(words_of(quote)))  # one item per type, place and quote
            if key in seen:
                continue
            seen.add(key)
            near = near_text(lines, segs, order, place)
            item = {"type": kind, "text": text, "quote": quote, "segment": first, "lines": lines,
                    "time": segs[first]["start"], "owner": None, "deadline": None}
            for field, name in (("owner", "d_owner"), ("deadline", "e_deadline")):
                value = clean(it.get(name))
                if value and value.lower() not in ("null", "none", "нет", "жоқ", "-"):
                    if said_nearby(value, near):
                        item[field] = value
                    else:
                        cleared += 1
            kept.append(item)
        if progress:
            progress(0.6 * (n + 1) / len(wins))
    kept.sort(key=lambda x: x["time"])
    not_adopted, later_failed = [], 0
    if check_later and any(i["type"] in ("decision", "task") for i in kept):
        before = len(failed)
        try:
            refusals = find_refusals(model, segments, failed)
            for item in kept:
                if item["type"] not in ("decision", "task"):
                    continue
                for by in refusal_candidates(item, refusals, segs, place):
                    try:
                        if confirmed(model, item, by, segments, place):
                            not_adopted.append({**item, "refused_by": by})
                            item["moved"] = True
                            break
                    except ModelError as e:
                        if fatal(e):
                            raise
                        failed.append({"window": "refusals", "error": str(e)})
        except ModelError as e:                             # the items stay; the page says the check did not finish
            failed.append({"window": "refusals", "error": str(e)})
        later_failed = len(failed) - before
        kept = [i for i in kept if not i.pop("moved", False)]
    if progress:
        progress(0.9)
    summary = ""
    if kept:
        listing = "\n".join(f"- ({i['type']}) {i['text']}" for i in kept)
        try:
            reply = chat(model, fill(SUMMARY_PROMPT, LANGUAGE=LANG[language], ITEMS=listing), SUMMARY_SCHEMA, 600)
            summary = clean(reply.get("summary")) if isinstance(reply, dict) else ""
        except ModelError as e:
            failed.append({"window": "summary", "error": str(e)})
    if progress:
        progress(1.0)
    return {"language": language, "model": model, "generated_by_ai": True, "summary": summary, "items": kept,
            "not_adopted": not_adopted, "later_check_failed": later_failed,
            "dropped_unsupported": dropped, "cleared_owner_or_deadline": cleared,
            "windows": len(wins), "failed_windows": failed}


def as_markdown(minutes, clock):
    L = LABELS[minutes["language"]]
    out = [f"# {L['title']}", "", f"> {L['ai']}", ""]
    if minutes["summary"]:
        out += [f"## {L['summary']}", "", clean(minutes["summary"]), ""]
    for kind in ("decision", "task", "fact"):
        rows = [i for i in minutes["items"] if i["type"] == kind]
        out += [f"## {L[kind]}", ""]
        if not rows:
            out += [f"_{L['none']}_", ""]
        for i in rows:
            extra = "".join(f"; {L[k2]}: {clean(i[k])}" for k, k2 in (("owner", "owner"), ("deadline", "due")) if i.get(k))
            out += [f"- **[{clock(i['time'])}]** {clean(i['text'])}{extra}", f"  - {L['quote']}: «{clean(i['quote'])}»"]
        out.append("")
    if minutes.get("later_check_failed"):
        out += [f"> {L['later_failed']}", ""]
    if minutes.get("not_adopted"):
        out += [f"## {L['not_adopted']}", ""]
        for i in minutes["not_adopted"]:
            r = i["refused_by"]
            out += [f"- **[{clock(i['time'])}]** {clean(i['text'])}", f"  - {L['quote']}: «{clean(i['quote'])}»",
                    f"  - {L['because']} **[{clock(r['time'])}]**: «{clean(r['quote'])}»"]
        out.append("")
    return "\n".join(out)
