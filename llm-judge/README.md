# llm-judge

LLM-as-a-judge study of poem **quality**: Google's Gemini (`gemini-4-hydrogen`) judges three poem sources written for the same
prompts, **one poem and all 13 criteria per call**: the **human poems** (ceiling), the **poems the Shaer authors released**, and our **verifier-guided search poems**.
Everything runs from one notebook, [`llm_as_a_judge.ipynb`](llm_as_a_judge.ipynb) (a CPU runtime is enough).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thebazshah/Shaer/blob/dev/llm-judge/llm_as_a_judge.ipynb)

Add the Colab secret `GEMINI_API_KEY` (key icon in the left bar), open the notebook, and run the sections in order.

## Design

| | |
|---|---|
| Unit of judgement | one call = one poem × all 13 criteria: the judge sees one poem with its request and returns 13 scores (1-5) in one JSON object; a prompt costs 3 calls |
| Order | poems are judged one at a time, so there is no position or contrast effect. The seeded, balanced order of the three systems inside a prompt (every block of six prompts uses each of the six orders once) only decides which is sent first |
| Hidden ids | `judge_one_poem/map.jsonl` stores for every prompt the poem ids (`<prompt id>:<system>`) and the normalised text; the judge never sees a system name or an id |
| Same treatment | all vowel marks, tatweel, punctuation, digits, Latin letters and markers removed; Persian/Urdu letter shapes mapped to Arabic; one numbered bayt per line, the same separator |
| Sample | the first `N` prompts of a seeded order, stratified by meter and length bucket (prompts where all three poems exist). `N = 400` is the first 400 of `N = 3481` |
| Criterion order | the 13 criteria are shown in a **random order, different for every poem** (seeded by the seed and the poem id, so a retry uses the same order); the order is stored with the result and the report checks the score by position |
| Scale | 1-5 with the Shaer paper's strict anchors and system prompt (`evaluation/judge_prompts_v2_strict.yaml`, text unchanged) |
| Thinking | `THINKING_LEVEL = "MEDIUM"` (options LOW, MEDIUM, HIGH = the model's default, XHIGH), sent as `generationConfig.thinkingConfig.thinkingLevel`, the REST form of the SDK's `ThinkingConfig(thinking_level=...)`; saved in `config.json`, a change mid-study is flagged |
| Decoding | temperature 0, JSON answer with a response schema; no explanation. Output limit 16384 tokens because the model's thinking counts against it (2048 gave empty answers); a cut-off answer is retried with twice the room |

### The 13 criteria

| # | criterion | group |
|---|---|---|
| 1-5 | description adherence, meaning, fluency, coherence, poeticness | the base paper's five (prompt text unchanged, except that Poeticness' sentence "Do not judge meter, rhyme consistency, or line-count adherence" is left out) |
| 6-8 | meter, rhyme, length | prosody, each judged independently, with the requested meter / requested length given where needed |
| 9-13 | naturalness of wording, rhyme-word naturalness, diction and classical register, progression and non-redundancy, overall quality | added; each criterion is scored independently of the others |

### Stop and resume

Same strategy as the other notebooks (`prosody-verifier/pv_colab.py`, `_phase`): the judge writes to the VM's disk and a background
thread uploads every changed file to `MyDrive/shaer-prosody/judge_one_poem/` through the Drive API (MD5-verified, JSONL only up to the last
complete line), once more when the cell finishes or is stopped (a stop then halts *Run all*). A new session copies back what it
resumes from. A call is identified by the poem id (`<prompt id>:<system>`); a finished poem is never made again, so a stop or a crash costs at most
the calls in flight, and raising `N` only adds the missing poems (N = 400 is 1,200 calls). Failed calls go to `errors.jsonl` and are tried again next run.
The stop button waits for calls already sent (they are paid for) and keeps their results.

### Tokens and money

Every result row has the input tokens, output tokens (answer + thinking) and `cost_usd`. The Gemini API reports tokens, not dollars:
the cost is tokens × `PRICE_INPUT_PER_M` / `PRICE_OUTPUT_PER_M` (USD per million tokens, set in section 1), or the API's own cost field
if a response carries one; with no prices it stays empty. `MAX_COST_USD` stops the run at a budget (it continues on the next run).
The report prints the totals and the projected cost of all 3,481 prompts.

The output folder is `judge_one_poem`, **not** `judge`: an earlier run of the 13-calls-per-prompt design (three poems A/B/C per call) writes to `judge` and is never read or changed by this notebook.

## Files

| File | What |
|---|---|
| `judge_core.py` | criteria and prompts, text normalisation, sampling and balanced orders, the Gemini client (tokens, cost, retries), the resumable runner, the report |
| `judge_colab.py` | notebook helpers: Drive mirror (stop/resume), data lookup, preview, test call, run, report |
| `llm_as_a_judge.ipynb` | the notebook (version = `judge_core.__version__`; bump both together) |
| `tests/` | unit tests without a network (`python -m pytest llm-judge/tests`) |

Reads (never written): `MyDrive/shaer-prosody/m4/test/selected/<condition>.jsonl` (search poems, with the human poem and the request
facts), `MyDrive/shaer-repro-yehia/runs/e0/generations.jsonl` (released Shaer poems; else `shaer-prosody/m0/sources/e0`).
Writes: `MyDrive/shaer-prosody/judge_one_poem/` → `map.jsonl`, `results.jsonl`, `transcripts.jsonl`, `errors.jsonl`, `config.json`, `judge_report.md`, `scores.csv`.

### What is stored per call

* `results.jsonl`: poem id, system, the 13 scores, the criterion order used, tokens (in, out, thinking), cost, latency, model, time.
* `transcripts.jsonl`: the **exact system prompt and user prompt sent** and the **raw answer text of every attempt** (with finish reason and tokens), one row per call. It is written before the result row.
* `errors.jsonl`: a failed call with the raw answers of its attempts.

### When calls fail

Every failed call goes to `errors.jsonl` with the raw answers, tokens and cost of its attempts (failed attempts are paid for). The run
stops by itself after 10 failures in a row and prints the first error. The usual cause is `finish=MAX_TOKENS` with an empty answer:
the thinking used the whole output limit; raise `MAX_OUTPUT_TOKENS` or lower `THINKING_LEVEL`.

## Known limits (state them in the paper)

* Thirteen criteria in one answer can leak into each other (a halo effect). The prompt asks for independent scores and the criterion order is random per poem, which spreads any order effect evenly over the criteria instead of removing it; the prosody criteria can be checked against the verifier.
* Poems are judged alone, so there is no ranking; win rates come from comparing the overall-quality scores (ties count half), which gives many ties on a 1-5 scale.
* An LLM is weak at scanning Arabic prosody: the meter and rhyme scores need a check against the verifier (join `scores.csv` on the poem ids).
* Gemini may recognise famous human poems from its training data.
* One pass, one call per poem: the judge's own run-to-run noise is not measured (temperature 0).
