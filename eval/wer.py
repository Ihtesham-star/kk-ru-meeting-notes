"""Word error rate with one fixed text normalisation, used for every system compared.

Normalisation: Unicode NFC, lower case, ё -> е, everything except letters, digits and spaces removed,
filler sounds (ыы, мм, ээ ...) dropped. WER = (substituted + deleted + inserted) / reference words.
"""
import re
import unicodedata

FILLER = re.compile(r"^(ы+|і+|і+хі|ыхы|м{2,}|э{2,}|а{3,})$")      # hesitation sounds, not words


def norm(text):
    t = unicodedata.normalize("NFC", text).lower().replace("ё", "е")
    t = re.sub(r"\b([а-яәғқңөұүһі])(?:-\1)+\b", r"\1\1\1", t)           # э-э, м-м, а-а-а written with hyphens
    t = re.sub(r"[^0-9a-zа-яәғқңөұүһі\s]", " ", t)
    return [w for w in t.split() if not FILLER.match(w)]


def errors(ref_words, hyp_words):
    """Edit distance between two word lists (rolling rows, so long transcripts are fine)."""
    prev = list(range(len(hyp_words) + 1))
    for i, r in enumerate(ref_words, 1):
        cur = [i] + [0] * len(hyp_words)
        for j, h in enumerate(hyp_words, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def wer(ref_text, hyp_text):
    """(error rate, reference words, error count). With an empty reference the rate is None unless both are empty:
    text written where nobody spoke is counted in the error count, never scored as perfect."""
    r, h = norm(ref_text), norm(hyp_text)
    e = errors(r, h)
    rate = e / len(r) if r else (0.0 if not h else None)
    return rate, len(r), e
