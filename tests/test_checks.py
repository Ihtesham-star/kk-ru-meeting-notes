"""Checks of the rules that decide what the minutes may say, with a fake language model.

    python tests/test_checks.py        # or: pytest tests

No GPU, no Ollama and no model download are needed: the language model is replaced by a function
that returns a prepared answer, so only the checking code is exercised. The tests of the minutes
rules need only the standard library; the three tests of the transcriber's helpers also need the
packages from requirements.txt (they are skipped under pytest, and reported as skipped here, when
those are missing).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from notes import minutes as M  # noqa: E402

EXTRACT, REFUSALS, CONFIRM, SUMMARY = "some wrong words", "Find every proposal", "the minutes recorded this", "checked items"


class Skipped(Exception):
    pass


def transcriber():
    """notes.transcribe, which imports torch and faster-whisper when loaded."""
    try:
        from notes import transcribe
    except ImportError as e:
        try:
            import pytest
        except ImportError:
            raise Skipped(str(e)) from e
        pytest.skip(str(e))
    return transcribe


def transcript(texts):
    segs = [{"id": i, "start": float(i), "end": i + 0.9, "text": t} for i, t in enumerate(texts)]
    by_id = {s["id"]: s for s in segs}
    order = [s["id"] for s in segs]
    return segs, by_id, order, {sid: n for n, sid in enumerate(order)}


def fake_model(monkey, answers):
    """Replace M.chat. `answers` maps a word found in the prompt to the reply for that prompt."""
    def chat(model, prompt, schema, max_tokens):
        for word, reply in answers.items():
            if word in prompt:
                return reply
        return {}
    monkey.append(M.chat)
    M.chat = chat


def restore(monkey):
    M.chat = monkey.pop()


# --- quotes -------------------------------------------------------------------------------------

LINES = ["ну что", "значит бюджет утвердили", "два миллиона", "тенге на март", "хорошо"]


def test_quote_over_three_short_lines_is_accepted():
    _, segs, order, place = transcript(LINES)
    quote = "бюджет утвердили два миллиона тенге"
    share, run, lines = M.locate(quote, 2, segs, order, place)
    assert M.supported(quote, share, run)
    assert lines == [1, 2, 3]


def test_short_exact_quote_is_placed_on_its_own_line():
    _, segs, order, place = transcript(LINES)
    share, run, lines = M.locate("значит бюджет утвердили", 2, segs, order, place)
    assert share == 1.0 and lines == [1]


def test_changed_number_is_rejected():
    _, segs, order, place = transcript(LINES)
    quote = "бюджет утвердили три миллиона тенге"
    share, run, _ = M.locate(quote, 2, segs, order, place)
    assert not M.supported(quote, share, run)


def test_two_word_quote_is_rejected():
    _, segs, order, place = transcript(LINES)
    share, run, _ = M.locate("два миллиона", 2, segs, order, place)
    assert not M.supported("два миллиона", share, run)


def test_quote_cannot_reach_further_than_two_lines():
    _, segs, order, place = transcript(LINES)
    _, _, lines = M.locate(" ".join(LINES), 0, segs, order, place)
    assert lines[-1] <= 2
    _, _, lines = M.locate(" ".join(LINES), 4, segs, order, place)
    assert lines[0] >= 2


def test_long_quote_needs_most_of_its_words_in_the_transcript():
    source = "значит бюджет утвердили два миллиона тенге на март"
    half = "значит бюджет утвердили два миллиона а потом решили купить ещё склад"      # 5 of 11 words stand there
    assert not M.quote_match(half, source)
    assert M.quote_match("значит бюджет утвердили два миллиона тенге и всё", source)   # 6 of 8


def test_short_quote_must_match_letter_for_letter():
    source = "договорились встретиться завтра"
    assert M.quote_match("договорились встретиться завтра", source)
    assert not M.quote_match("договорилис встретиться завтра", source)      # one letter off: fine in a long quote only
    assert M.same_word("договорилис", "договорились")


def test_line_markers_copied_by_the_model_are_ignored():
    assert M.quote_words("[3] значит бюджет [ 12 ] утвердили") == ["значит", "бюджет", "утвердили"]
    assert M.quote_match("[3] значит бюджет утвердили", "значит бюджет утвердили два миллиона тенге")


def test_similar_words_with_another_meaning_are_not_the_same():
    assert not M.same_word("готов", "неготов")
    assert not M.same_word("барады", "бармайды")
    assert not M.same_word("аморально", "морально")          # only the first-three-letters rule stops these
    assert not M.same_word("заплатили", "оплатили")
    assert not M.same_word("склад12", "склад13")             # digits must be equal


# --- owner and deadline -------------------------------------------------------------------------

def test_owner_said_nearby_is_kept_in_another_grammatical_form():
    assert M.said_nearby("Асель", "асельге айтыңыз отчёт дайындасын")


def test_owner_is_looked_for_only_a_few_words_away():
    task, long_line = "подготовь отчёт до понедельника", "слово " * 9
    for texts, at in ((["асель", long_line, task], 2), ([task, long_line, "асель"], 0)):      # before and after
        _, segs, order, place = transcript(texts)
        assert not M.said_nearby("Асель", M.near_text([at], segs, order, place))
    _, segs, order, place = transcript(["асель", "да", task])
    assert M.said_nearby("Асель", M.near_text([2], segs, order, place))


def test_owner_is_looked_for_only_a_few_lines_away():
    _, segs, order, place = transcript(["асель", "да", "да", "да", "подготовь отчёт до понедельника"])
    assert not M.said_nearby("Асель", M.near_text([4], segs, order, place))


def test_invented_owner_is_cleared_and_item_kept():
    segs, *_ = transcript(["коллеги начинаем", "нужно подготовить отчёт по складу до четверга", "хорошо"])
    monkey = []
    fake_model(monkey, {EXTRACT: {"items": [{"a_segment": 1, "b_quote": "нужно подготовить отчёт по складу до четверга",
                                              "c_type": "task", "d_owner": "Данияр", "e_deadline": "до четверга",
                                              "f_sentence": "Подготовить отчёт по складу."}]},
                        SUMMARY: {"summary": "Нужен отчёт по складу."}})
    try:
        m = M.make_minutes({"segments": segs}, "ru", check_later=False)
    finally:
        restore(monkey)
    assert len(m["items"]) == 1
    assert m["items"][0]["owner"] is None and m["items"][0]["deadline"] == "до четверга"
    assert m["cleared_owner_or_deadline"] == 1 and m["summary"] == "Нужен отчёт по складу."


def test_item_with_invented_quote_is_dropped():
    segs, *_ = transcript(["коллеги начинаем", "нужно подготовить отчёт по складу до четверга"])
    monkey = []
    fake_model(monkey, {EXTRACT: {"items": [{"a_segment": 1, "b_quote": "решили купить новый склад за десять миллионов",
                                         "c_type": "decision", "d_owner": None, "e_deadline": None,
                                         "f_sentence": "Купить новый склад."}]}})
    try:
        m = M.make_minutes({"segments": segs}, "ru", check_later=False)
    finally:
        restore(monkey)
    assert m["items"] == [] and len(m["dropped_unsupported"]) == 1


# --- refused proposals --------------------------------------------------------------------------

SPLIT = ["давайте встречу проведём", "в пятницу в десять утра", "да", "угу", "нет", "давайте лучше в понедельник"]
PAIR = {"refusals": [{"a_proposal_segment": 1, "b_proposal_quote": "встречу проведём в пятницу в десять утра",
                      "c_refusal_segment": 5, "d_refusal_quote": "нет давайте лучше в понедельник"}]}


def test_refusal_cut_into_two_lines_is_found():
    segs, by_id, _, place = transcript(SPLIT)
    monkey = []
    fake_model(monkey, {REFUSALS: PAIR})
    try:
        found = M.find_refusals("m", segs, [])
    finally:
        restore(monkey)
    assert len(found) == 1 and found[0]["lines"] == [0, 1] and found[0]["by"]["segment"] == 4
    near = {"lines": [0], "quote": "давайте встречу проведём", "type": "decision"}
    far = {"lines": [5], "quote": "давайте лучше в понедельник", "type": "decision"}
    assert len(M.refusal_candidates(near, found, by_id, place)) == 1
    assert M.refusal_candidates(far, found, by_id, place) == []


def test_refusal_far_away_counts_only_when_few_words_lie_between():
    first, last = "предлагаю собраться в пятницу в десять", "нет в пятницу не получится"
    pair = {"refusals": [{"a_proposal_segment": 0, "b_proposal_quote": first, "c_refusal_segment": 13, "d_refusal_quote": last}]}
    monkey = []
    fake_model(monkey, {REFUSALS: pair})
    try:
        near, *_ = transcript([first] + ["да"] * 12 + [last])
        far, *_ = transcript([first] + ["слово " * 12] * 12 + [last])
        assert len(M.find_refusals("m", near, [])) == 1
        assert M.find_refusals("m", far, []) == []
    finally:
        restore(monkey)


def test_refusal_with_invented_words_is_ignored():
    segs, *_ = transcript(SPLIT)
    pair = PAIR["refusals"][0]
    for change in ({"d_refusal_quote": "нет это слишком дорого для нас"},                 # refusal never said
                   {"b_proposal_quote": "давайте купим новый склад в этом месяце"},        # proposal never said
                   {"a_proposal_segment": 5, "b_proposal_quote": "нет давайте лучше в понедельник",
                    "c_refusal_segment": 1, "d_refusal_quote": "встречу проведём в пятницу в десять утра"}):   # refusal before proposal
        monkey = []
        fake_model(monkey, {REFUSALS: {"refusals": [{**pair, **change}]}})
        try:
            assert M.find_refusals("m", segs, []) == [], change
        finally:
            restore(monkey)


MEETING = ["давайте дежурным в субботу будет тимур", "я в субботу везу команду на соревнования не смогу",
           "хорошо тогда в субботу дежурит бахыт"]
ITEMS = {"items": [{"a_segment": 0, "b_quote": "давайте дежурным в субботу будет тимур", "c_type": "decision",
                    "d_owner": None, "e_deadline": None, "f_sentence": "Тимур дежурит в субботу."},
                   {"a_segment": 2, "b_quote": "тогда в субботу дежурит бахыт", "c_type": "decision",
                    "d_owner": None, "e_deadline": None, "f_sentence": "В субботу дежурит Бахыт."}]}
REFUSED = {"refusals": [{"a_proposal_segment": 0, "b_proposal_quote": "давайте дежурным в субботу будет тимур",
                         "c_refusal_segment": 1, "d_refusal_quote": "я в субботу везу команду на соревнования не смогу"}]}


def minutes_with_verdict(verdict):
    segs, *_ = transcript(MEETING)
    monkey = []
    fake_model(monkey, {EXTRACT: ITEMS, REFUSALS: REFUSED, CONFIRM: {"reply_means": verdict}, SUMMARY: {"summary": "x"}})
    try:
        return M.make_minutes({"segments": segs}, "ru")
    finally:
        restore(monkey)


def test_refused_proposal_moves_to_not_adopted_with_the_refusing_words():
    m = minutes_with_verdict("refuses")
    assert [i["text"] for i in m["items"]] == ["В субботу дежурит Бахыт."]
    assert len(m["not_adopted"]) == 1
    assert m["not_adopted"][0]["refused_by"]["quote"] == "я в субботу везу команду на соревнования не смогу"
    assert "moved" not in m["not_adopted"][0]


def test_item_stays_when_the_second_question_does_not_say_refused():
    m = minutes_with_verdict("other")
    assert len(m["items"]) == 2 and m["not_adopted"] == []


# --- transcript lines ---------------------------------------------------------------------------

def test_every_line_reaches_the_model():
    segs, *_ = transcript(["да"] * 300 + ["слово " * 30] * 20)
    for overlap, budget in ((0, None), (8, 2400)):
        groups = M.windows(segs, overlap=overlap, budget=budget)
        seen = {int(line[1:line.index("]")]) for g in groups for line in g}
        assert seen == set(range(320))


def test_lines_are_cut_at_pauses():
    words = [{"w": "a", "s": 0.5, "e": 1.0}, {"w": "b", "s": 1.45, "e": 1.8}, {"w": "c", "s": 2.0, "e": 2.2}]
    T = transcriber()
    assert [len(line) for line in T.lines_at_pauses(words)] == [1, 2]
    assert T.lines_at_pauses([]) == []


def test_subtitles_run_across_a_short_line_break():
    result = {"segments": [{"text": "a", "start": 0, "end": 0.5, "words": [{"w": "a", "s": 0, "e": 0.5}]},
                           {"text": "b", "start": 1.0, "end": 1.5, "words": [{"w": "b", "s": 1.0, "e": 1.5}]}]}
    assert transcriber().as_srt(result).count("-->") == 1


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except Skipped as e:
            print("SKIP", name, e)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL", name, type(e).__name__, e)
    print(f"{len(tests) - failed} of {len(tests)} passed")
    sys.exit(1 if failed else 0)
