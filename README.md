# Meeting notes for Kazakh, Russian and mixed speech

Give it a recording of a meeting or call. It returns the transcript with timestamps and a set of
minutes (decisions, tasks with owner and deadline, key facts), each item backed by a quote from the
transcript. Everything runs on your own machine; the only network call is to Ollama on localhost.

Status: working first version, measured in December 2026. A prototype with published numbers and
known limits (below), not a finished product.

![Transcript on the left, minutes with a quote and time for every item on the right](docs/screenshot_transcript_minutes.jpg)

A scripted test meeting in mixed Kazakh and Russian. Clicking a time plays that moment.

![A proposal that the meeting refused, shown with the words that refused it](docs/screenshot_not_adopted.jpg)

Proposals that were refused later are listed apart, with the refusing words.

## Run

    pip install -r requirements.txt                      # torch first, in the build for your GPU
    python tools/get_models.py models                    # the recogniser, about 2.3 GB
    ollama pull hf.co/mradermacher/Qwen3.5-9B-Kazakh-GGUF:Q8_0
    python server.py                                     # then open http://127.0.0.1:8756

Needs Python 3.12, ffmpeg and ffprobe on PATH, and Ollama running. Tested on Windows 11 with one
NVIDIA GPU; not tested on other systems or without a GPU.

## How it works

1. ffmpeg decodes the file; Silero VAD cuts it into pieces of at most 22 s.
2. GigaAM Multilingual Large (CTC) transcribes each piece with word times. It writes no
   punctuation and spells numbers as words. Each piece's text is cut into transcript lines at
   every pause of 0.45 s or more, so a change of speaker usually starts a new line.
3. The language model reads the transcript in sections of about 1,200 characters and lists
   candidate items, each with a word-for-word quote and the line it came from.
4. Code checks every quote against the transcript (at least 5 words in a row and 70% of the quote
   must be there; a quote of 3 or 4 words must be there whole and exactly). Items that fail are
   dropped. An owner or deadline that was not said near the quote is cleared. The model never
   rewrites the transcript.
5. A second pass lists proposals that a later line refuses or replaces, with a quote for each side,
   both checked in code. For a decision or task resting on such a proposal the model gets one
   narrow question about that item; only if it again says "refused" or "replaced" does the item
   move to a separate list, "Proposed but not adopted", shown with the words that refused it.
6. The short summary is written only from the items that stayed.

No agent framework is used: the steps are fixed, so plain code with direct model calls is simpler
to test. An MCP interface could be added later as a second way in.

## Measured results

### Transcript (word error rate, lower is better)

1,595 real recordings from the held-out test part of ISSAI KSC2, scored with the rules in
`eval/wer.py`. The comparison was run in a separate test project; its runner and the recordings are
not in this repository, so this table cannot be rerun from here.

| Recogniser | Licence | Mixed Kazakh-Russian | Pure Kazakh | Russian | Russian words inside Kazakh heard |
|---|---|---|---|---|---|
| GigaAM Multilingual Large (used here) | MIT | 15.3% | 12.3% | 9.3% | 86% |
| GigaAM Multilingual 220M | MIT | 18.5% | 14.7% | 10.8% | 81% |
| abilmansplus/whisper-turbo-ksc2 | MIT | 17.9% | 14.9% | 12.9% | 73% |

Three 10-minute recordings joined from the same test part (podcasts, talk show, radio):
13.1%, 14.3%, 13.2%. Transcription ran 62 to 83 times faster than real time on an RTX 5090.
A full one-hour file has not been timed yet.

Pass marks seen in public requests for such tools are 10 to 15% word errors, so this sits at the edge.

### Minutes (planted-facts test)

18 scripted meetings (6 Russian, 6 Kazakh, 6 mixed; invented people and companies) with a key of
planted items. Run with `python eval/minutes_test.py`; scored in code, no model as judge.
This is on clean text, without recognition errors.

The meetings are in two halves of 9. The prompts and rules were changed while looking at errors
in the "tuning" half only. The "unseen" half was only run and counted, so its column is the one
to trust. "First version" is the method before those changes, scored with the same rules.

| | First version, all 18 | Now, all 18 | Now, unseen 9 |
|---|---|---|---|
| Decisions found | 41 of 58 | 51 of 58 | 25 of 29 |
| Tasks found | 64 of 76 | 71 of 76 | 34 of 37 |
| Facts found (amounts, dates, counts) | 44 of 71 | 52 of 71 | 25 of 34 |
| Task owner, when the task was found | 58 right, 3 wrong, 3 missing | 70 right, 1 missing | 34 right |
| Task deadline, when one was said | 47 right, 3 missing; 1 given where none was said | 53 right, 1 missing | 25 right, 1 missing |
| Rejected proposals listed as a decision or task | 11 of 39 | 8 of 39 | 4 of 19 |
| Rejected proposals kept as a fact | 6 | 6 | 3 |
| Moved to "proposed but not adopted" | - | 15 (13 on a rejected proposal, 0 planted decisions or tasks) | 5 (5, 0) |
| Sections lost to a model failure | 2 | 0 | 0 |
| Time for the 18 meetings | 363 s | 550 s | |

Known weaknesses: about a quarter of the facts are still missed (in the Russian meetings almost
half: 13 of 24 found); 8 of 39 rejected proposals are still listed as a decision or task, 6 of
them in the mixed-language meetings, and 6 more are kept as facts. Of 299 items kept, 111 matched
nothing in the key. They were not checked one by one: the key lists only planted items, so some
are real points and some may be wrong or trivial. The first version kept 200 items with 33 such.

### The whole chain on spoken meetings

The scripted meetings were spoken by two synthetic voices (`eval/speak_meetings.py`), transcribed,
turned into minutes and scored (`python eval/minutes_audio_test.py --half unseen`, 37 minutes of
audio; `--half tuning` for the other 9). The matching rule allows for recognised spelling and uses
word times; on the same clean-text minutes it agrees with the text rule except for one decision
(26 against 25; `--check-scorer --half unseen`).

The first run used transcript lines of up to 22 s. 110 of its 111 lines held more than one speaker
turn (493 turns in all), so "I will do it" had no visible speaker and a proposal and its refusal
often stood in one line. Lines are now cut at pauses (538 lines for the same audio), and the
minutes step accepts a quote that runs over neighbouring short lines.

| Unseen 9 meetings | Clean text | Audio, lines up to 22 s | Audio, lines cut at pauses |
|---|---|---|---|
| Word errors in the transcript | - | 4.3% (177 of 4,128) | same transcript words |
| Decisions found | 25 of 29 | 26 of 29 | 27 of 29 |
| Tasks found | 34 of 37 | 33 of 37 | 34 of 37 |
| Facts found | 25 of 34 | 30 of 34 | 26 of 34 |
| Task owner, when the task was found | 34 right | 22 right, 10 wrong, 1 missing | 26 right, 5 wrong, 3 missing |
| Task deadline, when one was said | 25 right, 1 missing | 22 right, 1 wrong, 1 missing; 1 invented | 23 right, 3 missing |
| Rejected proposals listed as a decision or task | 4 of 19 | 7 of 19 | 3 of 19 |
| Moved to "proposed but not adopted" | 5, all on a rejected proposal | 8: 3 on a rejected proposal, 2 planted items, 3 other | 8: 5 on a rejected proposal, 1 planted item, 2 other |
| Time | | transcript 16 s, minutes 351 s | transcript 15 s, minutes 310 s |

The other 9 meetings (the tuning half), spoken the same way and run on the same final code:
decisions 25 of 29, tasks 36 of 39, facts 27 of 37; owner 32 right, 2 wrong, 2 missing; rejected
proposals listed 3 of 20; 2 planted items wrongly moved to "not adopted".

What this shows and does not show:

- Finding decisions, tasks and facts survives recognition.
- Cutting lines at pauses halves the wrong owners and brings refused proposals back to the
  clean-text level. Owners are still short of clean text (26 of 34 against 34 of 34): without
  speaker labels a line does not say who is speaking.
- The spoken test flatters this step. The generator puts a fixed 0.45 s of silence after every turn, the
  same as the threshold, so every change of speaker is cut. Real people answer faster and
  pause in the middle of sentences; on real recordings 10 to 15% of the lines come out as a single
  word. The gain on real meetings is not measured.
- The 4.3% word error rate is for clean synthetic speech and says nothing about real meetings; on
  real conversational recordings the same recogniser made 13 to 15% (above).

## Limits

- No speaker labels yet; on the spoken test about a quarter of the task owners are wrong or missing (see above).
- Works on finished recordings, not live.
- The test recordings are KSC2; GigaAM's card does not say whether KSC2 was in its training data,
  so results on other audio may be worse.
- The scripted meetings and their keys were written and checked by language models, not by a
  native speaker.
- Recordings longer than 6 hours or files over 2 GB are refused.
- Minutes are marked as written by a language model; check each item by its quote and time.

## Parts and licences

| Part | Source | Licence |
|---|---|---|
| This repository's code | see `LICENSE` | MIT |
| Recogniser | ai-sage/GigaAM-Multilingual, revision large_ctc | MIT |
| Speech detection | Silero VAD, bundled with faster-whisper | MIT |
| Language model | issai/Qwen3.5-9B-Kazakh (GGUF build mradermacher/Qwen3.5-9B-Kazakh-GGUF) | Apache-2.0 |
| Test recordings | [issai/Kazakh_Speech_Corpus_2](https://huggingface.co/datasets/issai/Kazakh_Speech_Corpus_2) | MIT on the dataset card (the corpus's recipe repository says CC BY 4.0) |

The models and test recordings are not in this repository; each is downloaded from its source
under its own licence. The voices used for the spoken test are not included either:
`eval/speak_meetings.py` takes a folder with two sherpa-onnx VITS voices that read letters directly and
have two speakers each (`russian/` and `kazakh/`, each with `model.onnx` and `tokens.txt`), so the
spoken test cannot be rerun from this repository alone.

Test recordings: "KSC2: An Industrial-Scale Open-Source Kazakh Speech Corpus", ISSAI,
Interspeech 2022, doi 10.21437/Interspeech.2022-421.
Check each licence yourself before selling anything built on this.

## Files

- `server.py`, `web/index.html`: local page and API
- `notes/transcribe.py`, `notes/minutes.py`: the two steps
- `eval/wer.py`, `eval/minutes_test.py`, `eval/speak_meetings.py`,
  `eval/minutes_audio_test.py`, `eval/meetings/`: tests
- `results/minutes_test.json`, `results/minutes_audio_test.unseen.json`, `.tuning.json`: full output of the minutes tests
  (`.long_lines.json` and `.lines_only.json` are the earlier audio runs; `minutes_test.before_fix.json`
  is the first version's run, and the "First version" column is that file scored again by the current
  rules: `python eval/minutes_test.py --rescore results/minutes_test.before_fix.json`)
