"""Notebook helpers for the LLM-as-a-judge study (called from llm_as_a_judge.ipynb; plain Python, no shell).

The study judges the quality of three poem sources on the same prompts with Google's Gemini API, one poem and all 13 criteria per call:
  human poems (the ceiling), the poems the Shaer authors released, and our verifier-guided search poems.
The judging logic is in judge_core.py (unit-tested without a network); this file adds Google Drive and the stop / resume strategy
the other notebooks use (prosody-verifier/pv_colab.py: _phase):

  * the judge writes to the VM's own disk (/content/pv_local/shaer-prosody/judge), never through the Drive mount;
  * a background thread uploads every changed file to MyDrive/shaer-prosody/judge through the Drive API about every minute,
    each file checked by MD5 (JSONL files up to their last complete line);
  * when the step finishes or is stopped, a final verified upload runs before anything else, and a stop then halts Run all;
  * in a new session the step first copies back from Drive what it resumes from (map.jsonl, results.jsonl).

Reads (never written): MyDrive/shaer-prosody/m4/test/selected/<condition>.jsonl (the search poems, with the human poem and the
request facts), MyDrive/shaer-repro-yehia/runs/e0/generations.jsonl (the released Shaer poems; else
shaer-prosody/m0/sources/e0). Writes: MyDrive/shaer-prosody/judge_one_poem/ (map, results, transcripts, errors, config, report, scores.csv).
"""
from __future__ import annotations

import os
import pathlib
import sys
import threading

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
for p in (REPO / "colab", REPO / "prosody-verifier", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import judge_core as jc  # noqa: E402
import pv_colab as pv    # noqa: E402

__version__ = jc.__version__             # the notebook's version line must equal this
__updated__ = jc.__updated__
NOTEBOOK_REQUIRED = "2.5.0"
PROMPT_FILE = REPO / "evaluation" / "judge_prompts_v2_strict.yaml"
DEFAULT_SEARCH = "i2_k1_r8"              # the pre-registered search setting: 1 candidate per round, up to 8 rounds
SECRET = "GEMINI_API_KEY"
JUDGE_FOLDER = "judge_one_poem"          # under MyDrive/shaer-prosody; the older 13-calls-per-prompt study used "judge" and is never touched


def check_version(notebook_version: str) -> None:
    def key(v):
        import re
        return tuple(int(x) for x in re.findall(r"\d+", v)[:3])
    if key(notebook_version) >= key(NOTEBOOK_REQUIRED):
        print(f"✔ notebook v{notebook_version} works with the judge code v{__version__} (updated {__updated__})")
    else:
        print(f"⚠ NOTEBOOK TOO OLD: this notebook is v{notebook_version}, the judge code needs v{NOTEBOOK_REQUIRED} or newer. "
              "Reopen it from GitHub; everything on Drive is kept.")


def make_config(drive_base: str = "/content/drive/MyDrive") -> "pv.PVConfig":
    """The Drive mirror's configuration (the same folder as the other notebooks: MyDrive/shaer-prosody)."""
    pvc = pv.PVConfig(sc_cfg=None, drive_base=drive_base)
    pvc.root.mkdir(parents=True, exist_ok=True)
    print(f"LLM judge code v{__version__} | outputs -> {pvc.root / JUDGE_FOLDER} (mirrored to {pvc.drive_root / JUDGE_FOLDER})")
    return pvc


def judge_dir(pvc) -> pathlib.Path:
    d = pvc.root / JUDGE_FOLDER
    d.mkdir(parents=True, exist_ok=True)
    return d


def _first_existing(*paths) -> pathlib.Path | None:
    for p in paths:
        if p and pathlib.Path(p).exists():
            return pathlib.Path(p)
    return None


def find_sources(pvc, search_condition: str = DEFAULT_SEARCH) -> dict:
    """Where each poem source is on Drive. The search file is the one in m4/test/selected whose name contains
    `search_condition`; more than one match is refused (name it more precisely)."""
    base = pathlib.Path(pvc.drive_base)
    sel_dirs = [pvc.root / "m4" / "test" / "selected", pvc.drive_root / "m4" / "test" / "selected"]
    sel = next((d for d in sel_dirs if d.exists()), None)
    if sel is None:
        raise FileNotFoundError("no m4/test/selected folder on Drive: the search's test run must be summarised first "
                                "(pv.m4_report(pvc, 'test') in the main notebook)")
    hits = sorted(sel.glob(f"*{search_condition}*.jsonl"))
    if not hits:
        raise FileNotFoundError(f"no file with {search_condition!r} in {sel}: found {[p.name for p in sorted(sel.glob('*.jsonl'))]}")
    if len(hits) > 1:
        raise ValueError(f"{len(hits)} files match {search_condition!r} in {sel}: {[p.name for p in hits]}; "
                         "set SEARCH_CONDITION to something more specific")
    shaer = _first_existing(base / pv.BASELINE_FOLDER / "runs" / "e0" / "generations.jsonl",
                            pvc.root / "m0" / "sources" / "e0" / "generations.jsonl",
                            pvc.drive_root / "m0" / "sources" / "e0" / "generations.jsonl")
    if shaer is None:
        raise FileNotFoundError("the released Shaer poems (runs/e0/generations.jsonl or m0/sources/e0/generations.jsonl) are not on Drive")
    human = [p for p in (base / pv.DRIVE_FOLDER / "m5" / "test" / "runs" / "e1_released" / "generations.jsonl",
                         pvc.root / "m0" / "reference" / "generations.jsonl",
                         pvc.drive_root / "m0" / "reference" / "generations.jsonl") if p.exists()]
    return {"search": hits[0], "shaer": shaer, "human_files": human}


def load_data(pvc, search_condition: str = DEFAULT_SEARCH) -> dict:
    src = find_sources(pvc, search_condition)
    data = jc.load_sources(src["shaer"], src["search"], human_files=src["human_files"])
    data["files"] = {k: ([str(x) for x in v] if isinstance(v, list) else str(v)) for k, v in src.items()}
    return data


def check_data(pvc, search_condition: str = DEFAULT_SEARCH, n: int = 400) -> dict:
    """What the judge would use: the three source files, how many prompts have all three poems and all request facts, and
    the sample's stratum counts for n prompts. Reads only."""
    data = load_data(pvc, search_condition)
    print("files:")
    for k, v in data["files"].items():
        print(f"  {k}: {v}")
    r = data["report"]
    print(f"poems found: human {r['human']:,} | Shaer released {r['shaer_released']:,} | search {r['verifier_search']:,}")
    print(f"prompts with all three poems: {r['with_all_three']:,}; with all request facts too (eligible): {r['eligible']:,}")
    if any(r["missing_request_facts"].values()):
        print("  prompts missing a request fact:", r["missing_request_facts"])
    if not r["eligible"]:
        raise RuntimeError("no eligible prompt: check the file names above")
    order = jc.sample_order(data["meta"], jc.DEFAULT_SEED)[:n]
    strata: dict = {}
    for pid in order:
        m = data["meta"][pid]
        strata[(m["meter"], jc.bucket_of(m["requested_bayts"]))] = strata.get((m["meter"], jc.bucket_of(m["requested_bayts"])), 0) + 1
    by_bucket: dict = {}
    for (meter, b), c in strata.items():
        by_bucket[b] = by_bucket.get(b, 0) + c
    print(f"a sample of {len(order):,} prompts would have, by length bucket: {dict(sorted(by_bucket.items()))}")
    return data


def make_client(api_key: str, model: str = jc.DEFAULT_MODEL, price_in: float | None = None, price_out: float | None = None,
                generation_extra: dict | None = None, requests_per_minute: float = 0.0, max_output_tokens: int = 16384,
                thinking_level: str | None = "MEDIUM") -> "jc.GeminiClient":
    """thinking_level: "LOW", "MEDIUM", "HIGH" (the model's default), "XHIGH", or None for the model's default. It becomes
    generationConfig.thinkingConfig.thinkingLevel (the REST form of the SDK's ThinkingConfig(thinking_level=...))."""
    extra = {**jc.thinking_config(thinking_level), **(generation_extra or {})}
    return jc.GeminiClient(api_key, model, price_in=price_in, price_out=price_out, extra_generation_config=extra,
                           max_output_tokens=max_output_tokens, min_interval=(60.0 / requests_per_minute) if requests_per_minute else 0.0)


def test_call(client) -> None:
    """One tiny call to see that the key and the model name work, and what the API reports (tokens, cost). No file is written."""
    schema = {"type": "OBJECT", "properties": {"A": {"type": "INTEGER"}}, "required": ["A"]}
    out = client.call("Return valid JSON only.", 'Return {"A": 3}.', schema)
    print(f"model {client.model} | thinking level {client.thinking_level or 'model default (HIGH)'}")
    print("answer:", out["text"].strip()[:200])
    print("tokens:", out["usage"])
    print("cost:", out["cost_usd"], f"({out['cost_source']})", "| finish:", out["finish"], "| latency:", out["latency_sec"], "s")
    if out["usage"].get("thinking_tokens"):
        print(f"→ the model thought for {out['usage']['thinking_tokens']} tokens on this tiny question. Thinking counts against the output "
              "limit; the real calls need much more. Keep MAX_OUTPUT_TOKENS large (16384 or more), or lower THINKING_LEVEL "
              "(section 1).")
    if out.get("finish") == "MAX_TOKENS":
        print("⚠ the answer was cut off by the output limit: raise MAX_OUTPUT_TOKENS in section 1.")
    if out["cost_usd"] is None:
        print("→ the API reports tokens, not dollars. Set PRICE_INPUT_PER_M and PRICE_OUTPUT_PER_M (USD per million tokens, from "
              "your pricing page) in section 1 to see the cost of every call.")


def preview(pvc, search_condition: str = DEFAULT_SEARCH, prompts: int = 1) -> None:
    """Print what the judge would be sent for the first sampled prompt(s): the system prompt and the user message of one
    poem (all 13 criteria). No call is made."""
    data = load_data(pvc, search_condition)
    criteria, system = jc.load_criteria(PROMPT_FILE)
    order = jc.sample_order(data["meta"], jc.DEFAULT_SEED)
    rows = jc.build_map_rows(order, 0, prompts, data["meta"], data["poems"], jc.DEFAULT_SEED)
    print("=== system prompt ===\n" + system + "\n")
    for row in rows:
        first = row["order"][0]
        shown = jc.criteria_order(criteria, row["poems"][first]["poem_id"], jc.DEFAULT_SEED)
        print(f"(prompt {row['prompt_id']}: its three poems are sent as three separate calls, first the {first} poem; "
              "the judge is not told the source; the 13 criteria are shuffled per poem)\n")
        print("=== user message of one call ===\n" + jc.build_user_prompt(shown, row, first) + "\n")


@pv._phase(JUDGE_FOLDER)
def run(pvc, client, n: int = 400, search_condition: str = DEFAULT_SEARCH, seed: int = jc.DEFAULT_SEED, workers: int = 8,
        max_cost_usd: float = 0.0) -> "jc.RunStats":
    """Judge the first n sampled prompts: one call per poem (3 per prompt), each scoring the 13 criteria. Finished poems are
    kept: a new run, in this or another session, judges only the poems that are missing, and a larger n only adds prompts. Stop with the cell's stop
    button; it uploads what was written, then run the cell again."""
    criteria, system = jc.load_criteria(PROMPT_FILE)
    d = judge_dir(pvc)
    data = load_data(pvc, search_condition)
    jc.prepare_map(d, data, n, seed=seed, model=client.model, extra={"thinking_level": client.thinking_level or "model default (HIGH)"})
    stop = threading.Event()
    try:
        stats = jc.run_judge(d, client, criteria, system, n, workers=workers, max_cost_usd=max_cost_usd, stop_event=stop, seed=seed)
    except KeyboardInterrupt:
        stop.set()
        raise
    if stats.stopped and "fatal" in stats.stopped:
        print("■ " + stats.stopped)
    elif stats.stopped:
        print(f"■ {stats.stopped}; run the cell again to continue")
    return stats


@pv._phase(JUDGE_FOLDER)
def report(pvc, reps: int = 1000) -> str:
    """judge_report.md and scores.csv from what is judged so far (only prompts whose three poems are all judged)."""
    criteria, _ = jc.load_criteria(PROMPT_FILE)
    text = jc.report(judge_dir(pvc), criteria, reps=reps)
    try:
        from IPython.display import Markdown, display
        display(Markdown(text))
    except ImportError:
        print(text)
    return text


def progress(pvc, n: int = 400) -> None:
    """How far the judge is, without any call."""
    criteria, _ = jc.load_criteria(PROMPT_FILE)
    d = judge_dir(pvc)
    maprows = jc.read_jsonl(d / "map.jsonl")
    res = jc.read_jsonl(d / "results.jsonl")
    errs = jc.read_jsonl(d / "errors.jsonl")
    keys = jc.done_keys(res)
    want = min(n, len(maprows)) if maprows else n
    done_n = sum(1 for r in maprows[:want] if all(r["poems"][sy]["poem_id"] in keys for sy in jc.SYSTEMS))
    cost = sum(float(r.get("cost_usd") or 0.0) for r in res)
    tin = sum(r["tokens"]["input_tokens"] for r in res)
    tout = sum(r["tokens"]["output_tokens"] for r in res)
    print(f"prepared prompts: {len(maprows):,} | poems judged: {len(res):,} of {3 * want:,} | complete prompts (3 poems): {done_n:,} of {want:,} | "
          f"failed calls logged: {len(errs)} | tokens in/out {tin:,}/{tout:,} | spent: ${cost:.4f}")
