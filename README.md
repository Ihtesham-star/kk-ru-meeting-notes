# Meeting notes for Kazakh, Russian and mixed speech

Give it a recording of a meeting or call. It returns the transcript with timestamps and a set of
minutes (decisions, tasks with owner and deadline, key facts), each item backed by a quote from the
transcript. Everything runs on your own machine; the only network call is to Ollama on localhost.

Status: working first version, measured in December 2026. A prototype with published numbers and
known limits, not a finished product.

| Measured | Result |
|---|---|
| Word errors on real Kazakh and mixed Kazakh-Russian recordings (podcasts, talk shows, radio) | 12 to 15% |
| Speed of transcription on one RTX 5090, 10-minute recordings | 62 to 83 times faster than real time |
| Decisions and tasks found in scripted meetings, spoken and recognised (9 held-out meetings) | 61 of 66 |
| Tasks found in that test that were given the right owner | 26 of 34 |
| Refused proposals listed as a decision or task in that test | 3 of 19 (3 more kept as facts) |

How these were measured, the full tables and what they do not show: [docs/RESULTS.md](docs/RESULTS.md).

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

1. **Transcribe.** ffmpeg decodes the file, Silero VAD finds the speech, and GigaAM Multilingual
   Large writes the words with a time for each. Lines are cut at pauses.
2. **List.** A local language model (through Ollama) reads the transcript in small sections and
   lists decisions, tasks and facts, each with the exact words it rests on.
3. **Check in code.** Every quote must stand in the transcript; items that fail are dropped. An
   owner or deadline that was not said near the quote is removed. The model never rewrites the
   transcript.
4. **Refused proposals.** A second pass finds proposals that a later line refuses or replaces and
   lists them apart, with the refusing words.

The steps are fixed, so this is plain code with direct model calls and no agent framework.

## Limits

- No speaker labels yet: about a quarter of task owners are wrong or missing in the spoken test.
- Works on finished recordings, not live.
- The minutes test uses scripted meetings and synthetic voices; real meetings will score lower,
  and that has not been measured.
- Minutes are written by a language model. Check each item by its quote and time.

The full list is in [docs/RESULTS.md](docs/RESULTS.md).

## Tests

    python tests/test_checks.py          # or: pytest tests

These check the quote, owner, refusal and line-cutting rules with a fake language model, so they
need no GPU, no Ollama and no model download. The tests of the minutes rules run on the standard
library alone; the three for the transcriber's helpers need the packages from `requirements.txt`.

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
- `tests/test_checks.py`: rule checks with a fake model
- `docs/RESULTS.md`: method and full results
- `eval/wer.py`, `eval/minutes_test.py`, `eval/speak_meetings.py`,
  `eval/minutes_audio_test.py`, `eval/meetings/`: tests
- `results/minutes_test.json`, `results/minutes_audio_test.unseen.json`, `.tuning.json`: full output of the minutes tests
  (`.long_lines.json` and `.lines_only.json` are the earlier audio runs, `minutes_test.before_fix.json`
  the first version's run)
