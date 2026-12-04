"""LLM-as-a-judge for the three poem sources of the paper (human, released Shaer, verifier-guided search).

Pure Python (standard library; `requests` and `yaml` are imported where used), so every rule below is unit-tested without a
network. The Colab wrapper (judge_colab.py) adds the Drive mirror, the stop button and the notebook cells.

What one call is
----------------
One call = one prompt (a poetry request) x one criterion. The judge sees the three anonymous poems written for that
request, labelled A, B and C in a seeded, balanced random order, and scores each of them 1-5 on that one criterion
(the overall-quality call also ranks them). Nothing in the call says which poem is human or machine-written.

What is stored
--------------
  judge/map.jsonl       one row per sampled prompt: the order of the three poems, their ids, their NORMALISED text
  judge/results.jsonl   one row per finished call: scores by label and by system, tokens, cost, latency
  judge/errors.jsonl    calls that failed (not counted as done: the next run tries them again)
  judge/config.json     seed, model, systems (a changed seed/systems would change the sample, so it is refused)

Growing N
---------
The sample is a fixed ordering of the eligible prompts (stratified by meter and length bucket, seeded), and `n` takes its
first n prompts: N=400 is a prefix of N=3481. The order of the three poems also depends only on the prompt's position in
that ordering. A call is identified by (prompt id, criterion); a finished call is never made again.
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import dataclasses
import hashlib
import itertools
import json
import math
import os
import pathlib
import random
import re
import threading
import time
import unicodedata

__version__ = "1.0.0"                    # bump on every change of this code (and the notebook's version with it)
__updated__ = "2026-12-05 UTC"

SYSTEMS = ("human", "shaer_released", "verifier_search")     # the three poem sources, in this fixed reference order
SYSTEM_LABELS = {"human": "Human poems (ceiling)", "shaer_released": "Shaer released poems",
                 "verifier_search": "Verifier-guided search poems"}
POSITIONS = ("A", "B", "C")
DEFAULT_MODEL = "gemini-4-hydrogen"
DEFAULT_SEED = 2026
BUCKETS = ((1, 3, "1-3"), (4, 6, "4-6"), (7, 10, "7-10"), (11, 20, "11-20"))
SEPARATOR = " — "                         # between the two hemistichs of a bayt, the same for every poem


# ---------------------------------------------------------------------------------------------- the criteria
@dataclasses.dataclass(frozen=True)
class Criterion:
    key: str
    label: str
    group: str                 # "shaer" (the base paper's five), "prosody" (meter, rhyme, length), "added"
    body: str                  # definition + scoring text, in the base paper's strict style
    needs: tuple = ()          # extra request facts the judge is given: "description", "meter", "length"
    ranks: bool = False        # the call also returns a best-to-worst ranking of the three poems


def _base_body(template: str) -> str:
    """The base paper's own text for a metric: from 'Metric:' up to (not including) 'Return:' (definition, remarks, scoring)."""
    i = template.index("Metric:")
    j = template.index("\nReturn:")
    return template[i:j].strip()


PROSODY_NOTE = ("The vowel marks were removed from every poem on purpose, so do not penalise missing marks: read each line with "
                "its natural classical vowelisation.")

NEW_BODIES = {
    "meter": ("Metric: Meter\n\nDefinition:\nMeter measures whether the hemistichs follow the REQUESTED meter, as a prosodist "
              "would scan them (accepted licences such as zihaf and illa are allowed). Judge only the rhythm. Do not judge "
              "meaning, rhyme or length. " + PROSODY_NOTE + "\n\nScoring:\n"
              "1 = Almost no hemistich follows the requested meter; there is no recognisable rhythm of it.\n"
              "2 = Only a minority of the hemistichs follow the requested meter; a roughly similar rhythm, with frequent breaks.\n"
              "3 = About half of the hemistichs follow the requested meter, or many hemistichs break it.\n"
              "4 = Most hemistichs follow the requested meter; one or two hemistichs break it.\n"
              "5 = Every hemistich follows the requested meter."),
    "rhyme": ("Metric: Rhyme\n\nDefinition:\nRhyme measures whether the poem keeps one consistent rhyme (qafiya) at the end of "
              "its bayts: the same rhyme letter (rawi) and the same rhyme sound, as read. Judge only the rhyme. Do not "
              "judge meaning, meter or length. " + PROSODY_NOTE + "\n\nScoring:\n"
              "1 = There is no consistent rhyme; the bayts end on unrelated sounds.\n"
              "2 = Only a few bayts share a rhyme; the rhyme letter changes often.\n"
              "3 = A rhyme is present, but several bayts break it, change its sound, or reuse the same rhyme word mechanically.\n"
              "4 = One rhyme throughout with one slip: one bayt that breaks it or a clearly weak rhyme word.\n"
              "5 = One rhyme letter and one rhyme sound in every bayt, with proper rhyme words."),
    "length": ("Metric: Length\n\nDefinition:\nLength measures whether the poem has exactly the REQUESTED number of hemistichs "
               "(half-lines), with every bayt complete (two hemistichs). Count the hemistichs yourself. Judge only the "
               "length. Do not judge meaning, meter or rhyme.\n\nScoring:\n"
               "1 = The number of hemistichs is off by more than half of the requested number, or the poem is empty.\n"
               "2 = The number of hemistichs is off by about a third to a half of the requested number.\n"
               "3 = The number of hemistichs is off by three to four.\n"
               "4 = The number of hemistichs is off by one or two (one bayt too many or too few, or an unpaired last hemistich).\n"
               "5 = Exactly the requested number of hemistichs, and every bayt is complete."),
    "naturalness": ("Metric: Naturalness of Wording\n\nDefinition:\nNaturalness of Wording measures whether the words and word "
                    "order read as natural classical Arabic rather than being bent to fit a meter or a rhyme: filler words, "
                    "padding, forced inversions, or fragments added only to complete a line.\n\nScoring:\n"
                    "1 = Most lines are padded, forced or filled with meaningless words.\n"
                    "2 = Many lines contain filler, padding or strained word order.\n"
                    "3 = Several lines show padding or strained wording, but others read naturally.\n"
                    "4 = Natural wording, with one or two lines that look bent to the form.\n"
                    "5 = Every line reads as natural, deliberate wording; nothing looks added to fit the form."),
    "rhyme_words": ("Metric: Rhyme-Word Naturalness\n\nDefinition:\nRhyme-Word Naturalness measures whether the words that "
                    "end the bayts are meaningful, fit their sentence, and add to the line, instead of being chosen only "
                    "because they carry the rhyme. Do not judge whether the rhyme is consistent (that is a separate metric).\n\n"
                    "Scoring:\n"
                    "1 = Most rhyme words are meaningless, misfit, or obviously forced.\n"
                    "2 = Many rhyme words are forced, empty, or repeated mechanically.\n"
                    "3 = Some rhyme words are forced or filler, others fit.\n"
                    "4 = The rhyme words mostly fit and add meaning, with one or two weak ones.\n"
                    "5 = Every rhyme word is meaningful and fits its sentence; none looks chosen only for the rhyme."),
    "diction": ("Metric: Diction and Classical Register\n\nDefinition:\nDiction and Classical Register measures whether the "
                "vocabulary, idiom and tone belong to classical Arabic poetry and to the requested genre, rather than generic, "
                "modern, prose-like or repetitive wording.\n\nScoring:\n"
                "1 = The vocabulary and tone are not classical: modern, colloquial, prose-like or mechanical.\n"
                "2 = Mostly generic or modern wording, with a few classical words.\n"
                "3 = Classical in places, but generic, mixed in register, or repetitive in vocabulary.\n"
                "4 = Consistently classical in vocabulary and tone, with only minor generic wording.\n"
                "5 = Rich, precise classical diction and a consistent register that fits the genre throughout."),
    "progression": ("Metric: Progression and Non-Redundancy\n\nDefinition:\nProgression and Non-Redundancy measures whether each "
                    "bayt adds something new (a new image, idea, step or emotion), instead of repeating earlier lines or "
                    "re-stating the same idea in other words.\n\nScoring:\n"
                    "1 = The bayts repeat the same line or idea; there is no progression.\n"
                    "2 = Much repetition; little is added after the first bayts.\n"
                    "3 = Some bayts add something, others re-state earlier ones.\n"
                    "4 = Most bayts add something new, with a little redundancy.\n"
                    "5 = Every bayt adds something and the poem moves forward; nothing is redundant."),
    "overall": ("Metric: Overall Quality\n\nDefinition:\nOverall Quality is your overall judgement of each poem as classical "
                "Arabic poetry for the request: the quality of its meaning, language, imagery and form taken together. Also "
                "give the ranking of the three poems from best to worst.\n\nScoring:\n"
                "1 = A failed poem: broken, empty or off the request.\n"
                "2 = A weak poem.\n"
                "3 = An acceptable but ordinary poem.\n"
                "4 = A strong poem.\n"
                "5 = An exceptional poem."),
}


def load_criteria(prompt_file: str | os.PathLike) -> tuple[list[Criterion], str]:
    """The 13 criteria and the system prompt. The base paper's five metrics are taken from its own prompt file
    (evaluation/judge_prompts_v2_strict.yaml), the scoring text unchanged; the other eight are defined above in the same style."""
    import yaml
    cfg = yaml.safe_load(pathlib.Path(prompt_file).read_text(encoding="utf-8"))
    system = cfg["shared_system_prompt"]
    cut = system.index("Return valid JSON only")
    system = system[:cut].rstrip() + (
        "\n\nYou are shown three anonymous poems written for the same request, labelled A, B and C. Their order is random and "
        "carries no information. Score each poem on its own merits against the scale, one poem at a time; do not curve the "
        "scores to spread the three poems apart, and give the same score to poems that deserve it. Use only the text of the "
        "poems. Return valid JSON only.")
    out: list[Criterion] = []
    for key in ("description_adherence", "meaning", "fluency", "coherence", "poeticness"):
        m = cfg["metrics"][key]
        out.append(Criterion(key, m["label"], "shaer", _base_body(m["user_template"]),
                             needs=("description",) if m.get("requires_description") else ()))
    out += [
        Criterion("meter", "Meter", "prosody", NEW_BODIES["meter"], needs=("meter",)),
        Criterion("rhyme", "Rhyme", "prosody", NEW_BODIES["rhyme"]),
        Criterion("length", "Length", "prosody", NEW_BODIES["length"], needs=("length",)),
        Criterion("naturalness", "Naturalness of wording", "added", NEW_BODIES["naturalness"]),
        Criterion("rhyme_words", "Rhyme-word naturalness", "added", NEW_BODIES["rhyme_words"]),
        Criterion("diction", "Diction and classical register", "added", NEW_BODIES["diction"]),
        Criterion("progression", "Progression and non-redundancy", "added", NEW_BODIES["progression"]),
        Criterion("overall", "Overall quality", "added", NEW_BODIES["overall"], needs=("description",), ranks=True),
    ]
    return out, system


def response_schema(c: Criterion) -> dict:
    props = {p: {"type": "INTEGER"} for p in POSITIONS}
    required = list(POSITIONS)
    if c.ranks:
        props["ranking"] = {"type": "ARRAY", "items": {"type": "STRING", "enum": list(POSITIONS)}}
        required.append("ranking")
    return {"type": "OBJECT", "properties": props, "required": required}


def return_line(c: Criterion) -> str:
    if c.ranks:
        return ('Return:\n{"A": <integer 1-5>, "B": <integer 1-5>, "C": <integer 1-5>, '
                '"ranking": ["<best label>", "<middle label>", "<worst label>"]}')
    return 'Return:\n{"A": <integer 1-5>, "B": <integer 1-5>, "C": <integer 1-5>}'


def build_user_prompt(c: Criterion, row: dict) -> str:
    """The user message of one call, from a map row. The request facts a criterion needs come first; the three poems
    follow in the stored order; then the criterion's text and the answer format."""
    parts: list[str] = []
    if "description" in c.needs:
        parts.append("Input description:\n" + (row.get("description") or "").strip())
    if "meter" in c.needs:
        parts.append(f"Requested meter: {row['meter']}" + (f" (form: {row['form']})" if row.get("form") else ""))
    if "length" in c.needs:
        parts.append(f"Requested length: {row['requested_hemistichs']} hemistichs ({row['requested_bayts']} bayts). "
                     "Each numbered line below is one bayt of two hemistichs, separated by a dash.")
    for p in POSITIONS:
        parts.append(f"Poem {p}:\n{row['poems'][p]['text']}")
    parts.append(c.body)
    parts.append(return_line(c))
    return "\n\n".join(parts)


def parse_scores(text: str, c: Criterion) -> dict:
    """The judge's answer as {"A": int, "B": int, "C": int[, "ranking": [...]]}; ValueError if it is not valid."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    data = json.loads(t)
    if not isinstance(data, dict):
        raise ValueError("the answer is not a JSON object")
    out: dict = {}
    for p in POSITIONS:
        v = data.get(p)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or not 1 <= int(v) <= 5:
            raise ValueError(f"score for poem {p} is not an integer from 1 to 5: {v!r}")
        out[p] = int(v)
    if c.ranks:
        r = data.get("ranking")
        if not isinstance(r, list) or sorted(r) != sorted(POSITIONS):
            raise ValueError(f"ranking is not a permutation of A, B, C: {r!r}")
        out["ranking"] = list(r)
    return out


# ---------------------------------------------------------------------------------------------- poem normalisation
_KEEP = re.compile(r"[^ء-غف-ي ]")
_MAP = str.maketrans({"ٱ": "ا", "ک": "ك", "ی": "ي", "ې": "ي", "ۍ": "ي", "ہ": "ه", "ھ": "ه"})


def normalize_hemistich(line: str) -> str:
    """The same treatment for every poem: Unicode NFKC, every vowel mark and tatweel removed, a few Persian/Urdu letter
    shapes mapped to the Arabic ones, everything that is not an Arabic letter (punctuation, digits, Latin, markers) removed,
    spaces collapsed."""
    s = unicodedata.normalize("NFKC", str(line or ""))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.replace("ـ", "").translate(_MAP)
    s = _KEEP.sub(" ", s)
    return re.sub(r" +", " ", s).strip()


def split_hemistichs(text: str) -> list[str]:
    """One non-empty line = one hemistich (the baseline scorer's own rule); lines that become empty are dropped."""
    t = str(text or "").replace("\r", "\n").replace("\t", " ")
    return [h for h in (normalize_hemistich(x) for x in t.split("\n")) if h]


def format_poem(hemistichs: list[str]) -> str:
    """One bayt per numbered line, the two hemistichs joined by the same separator; an odd last hemistich stands alone."""
    lines = []
    for k, i in enumerate(range(0, len(hemistichs), 2), 1):
        lines.append(f"{k}. " + SEPARATOR.join(hemistichs[i:i + 2]))
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- the sample
def _h(*parts) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()


def bucket_of(requested_bayts) -> str:
    try:
        n = int(requested_bayts)
    except (TypeError, ValueError):
        return "?"
    for lo, hi, name in BUCKETS:
        if lo <= n <= hi:
            return name
    return ">20" if n > 20 else "?"


def sample_order(meta: dict[str, dict], seed: int) -> list[str]:
    """All prompt ids in a fixed order, stratified by (meter, length bucket) and seeded: in each stratum the prompts are
    shuffled by a hash of (seed, id) and given the key (position + 0.5) / stratum size, then everything is sorted by
    that key. Any prefix is therefore close to proportional in every stratum, and a prefix of a longer order is the
    shorter order (N=400 is the first 400 of N=3481)."""
    strata: dict[tuple, list[str]] = {}
    for pid, m in meta.items():
        strata.setdefault((m.get("meter"), bucket_of(m.get("requested_bayts"))), []).append(pid)
    keyed = []
    for ids in strata.values():
        ids = sorted(ids, key=lambda i: _h(seed, "stratum", i))
        for pos, pid in enumerate(ids):
            keyed.append(((pos + 0.5) / len(ids), _h(seed, "tie", pid), pid))
    return [pid for _, _, pid in sorted(keyed)]


PERMUTATIONS = list(itertools.permutations(SYSTEMS))      # the 6 orders of the three systems


def permutation_for(rank: int, seed: int) -> tuple:
    """The order (labels A, B, C) of the three systems for the prompt at position `rank` of the sample order. Balanced:
    every consecutive block of six prompts uses each of the six orders exactly once (in a seeded order), so every system is
    in every position equally often, and the choice does not depend on N."""
    block, idx = divmod(rank, len(PERMUTATIONS))
    order = list(range(len(PERMUTATIONS)))
    random.Random(_h(seed, "perm", block)).shuffle(order)
    return PERMUTATIONS[order[idx]]


def build_map_rows(order: list[str], start: int, stop: int, meta: dict[str, dict], poems: dict[str, dict[str, str]],
                   seed: int) -> list[dict]:
    """Map rows for sample positions start..stop-1. `meta[id]` has meter, form, requested_bayts, description; `poems[system][id]`
    is the raw poem text. The stored text is the NORMALISED, formatted poem the judge will see."""
    rows = []
    for rank in range(start, min(stop, len(order))):
        pid = order[rank]
        m = meta[pid]
        req_bayts = int(m["requested_bayts"])
        perm = permutation_for(rank, seed)
        entry = {}
        for pos, system in zip(POSITIONS, perm):
            hs = split_hemistichs(poems[system][pid])
            entry[pos] = {"system": system, "poem_id": f"{pid}:{system}", "n_hemistichs": len(hs), "text": format_poem(hs)}
        rows.append({"rank": rank, "prompt_id": pid, "meter": m["meter"], "form": m.get("form") or "",
                     "requested_bayts": req_bayts, "requested_hemistichs": req_bayts * 2, "bucket": bucket_of(req_bayts),
                     "description": m.get("description") or "", "order": list(perm), "poems": entry})
    return rows


def read_jsonl(path: pathlib.Path) -> list[dict]:
    rows = []
    if not pathlib.Path(path).exists():
        return rows
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue                 # a half-written last line after a stop: ignored, the call is made again
    return rows


def append_jsonl(path: pathlib.Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


# ---------------------------------------------------------------------------------------------- the Gemini client
class FatalAPIError(RuntimeError):
    """An answer that no retry can fix (a wrong key, an unknown model, a refused request): the run stops and says why."""


@dataclasses.dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0          # the answer plus the model's thinking tokens (billed as output)
    thinking_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0


def extract_usage(resp: dict) -> Usage:
    u = (resp or {}).get("usageMetadata") or {}
    cand, think = int(u.get("candidatesTokenCount") or 0), int(u.get("thoughtsTokenCount") or 0)
    return Usage(input_tokens=int(u.get("promptTokenCount") or 0), output_tokens=cand + think, thinking_tokens=think,
                 cached_tokens=int(u.get("cachedContentTokenCount") or 0),
                 total_tokens=int(u.get("totalTokenCount") or 0))


def extract_cost(resp: dict, usage: Usage, price_in: float | None, price_out: float | None) -> tuple[float | None, str]:
    """(dollars, where it comes from). The Gemini API reports tokens, not dollars: if the response carries a cost field
    itself it is used; otherwise the cost is tokens x the price per million tokens you configured; with no prices, None."""
    u = (resp or {}).get("usageMetadata") or {}
    for k in ("costUsd", "cost_usd", "cost"):
        if isinstance(u.get(k), (int, float)):
            return float(u[k]), "reported by the API"
        if isinstance((resp or {}).get(k), (int, float)):
            return float((resp or {})[k]), "reported by the API"
    if price_in is None or price_out is None:
        return None, "no prices set"
    billed_in = max(usage.input_tokens - usage.cached_tokens, 0)
    return (billed_in * price_in + usage.output_tokens * price_out) / 1e6, "tokens x configured price"


class GeminiClient:
    """Google's Gemini REST API (generateContent), with a JSON response schema. Each call returns the answer text, the
    token counts and the cost. Retries 429 / 5xx / network errors with backoff (honouring Retry-After); a 400/401/403/404
    raises FatalAPIError with the API's own message."""

    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, api_key: str, model: str = DEFAULT_MODEL, *, price_in: float | None = None,
                 price_out: float | None = None, temperature: float = 0.0, max_output_tokens: int = 2048,
                 extra_generation_config: dict | None = None, timeout: float = 180.0, max_retries: int = 6,
                 min_interval: float = 0.0, session=None) -> None:
        if not api_key:
            raise FatalAPIError("the Gemini key is missing: add the Colab secret GEMINI_API_KEY and run section 1 again")
        self.api_key, self.model = api_key, model
        self.price_in, self.price_out = price_in, price_out
        self.temperature, self.max_output_tokens = temperature, max_output_tokens
        self.extra = dict(extra_generation_config or {})
        self.timeout, self.max_retries, self.min_interval = timeout, max_retries, min_interval
        self._session = session
        self._lock, self._last = threading.Lock(), 0.0

    def _post(self, payload: dict):
        import requests
        if self.min_interval:
            with self._lock:
                wait = self._last + self.min_interval - time.time()
                self._last = max(time.time(), self._last) + (self.min_interval if wait <= 0 else 0)
            if wait > 0:
                time.sleep(wait)
        post = self._session.post if self._session else requests.post
        return post(self.URL.format(model=self.model), headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                    json=payload, timeout=self.timeout)

    def payload(self, system_prompt: str, user_prompt: str, schema: dict) -> dict:
        cfg = {"temperature": self.temperature, "responseMimeType": "application/json", "responseSchema": schema,
               "maxOutputTokens": self.max_output_tokens}
        cfg.update(self.extra)
        return {"systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}], "generationConfig": cfg}

    def call(self, system_prompt: str, user_prompt: str, schema: dict) -> dict:
        payload = self.payload(system_prompt, user_prompt, schema)
        t0, last = time.time(), ""
        for attempt in range(self.max_retries + 1):
            try:
                r = self._post(payload)
            except Exception as exc:                         # network errors, timeouts
                last = f"{exc.__class__.__name__}: {str(exc)[:200]}"
                r = None
            if r is not None:
                if r.status_code == 200:
                    resp = r.json()
                    cands = resp.get("candidates") or []
                    parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                    usage = extract_usage(resp)
                    cost, source = extract_cost(resp, usage, self.price_in, self.price_out)
                    finish = (cands[0].get("finishReason") if cands else None) or (resp.get("promptFeedback") or {}).get("blockReason")
                    return {"text": text, "usage": dataclasses.asdict(usage), "cost_usd": cost, "cost_source": source,
                            "finish": finish, "latency_sec": round(time.time() - t0, 3), "attempts": attempt + 1}
                body = r.text[:400]
                if r.status_code in (400, 401, 403, 404):
                    raise FatalAPIError(f"HTTP {r.status_code} from the Gemini API: {body}")
                last = f"HTTP {r.status_code}: {body[:200]}"
                retry_after = r.headers.get("Retry-After") if hasattr(r, "headers") else None
            else:
                retry_after = None
            if attempt >= self.max_retries:
                break
            try:
                delay = float(retry_after) if retry_after else min(60.0, 2.0 * 2 ** attempt)
            except ValueError:
                delay = 5.0
            time.sleep(delay + random.random())
        raise RuntimeError(f"Gemini call failed after {self.max_retries + 1} attempts: {last}")


# ---------------------------------------------------------------------------------------------- the run
@dataclasses.dataclass
class RunStats:
    done_before: int = 0
    made: int = 0
    errors: int = 0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    stopped: str = ""


def done_keys(results: list[dict]) -> set[tuple]:
    return {(r["prompt_id"], r["criterion"]) for r in results}


def _one_call(client, system_prompt: str, row: dict, c: Criterion, max_parse_tries: int = 3) -> dict:
    user = build_user_prompt(c, row)
    last = ""
    totals = {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cached_tokens": 0, "total_tokens": 0}
    cost, source = None, ""
    t0 = time.time()
    for attempt in range(1, max_parse_tries + 1):
        out = client.call(system_prompt, user, response_schema(c))
        for k in totals:
            totals[k] += int(out["usage"].get(k) or 0)
        if out.get("cost_usd") is not None:
            cost = (cost or 0.0) + out["cost_usd"]
        source = out.get("cost_source", source)
        try:
            scores = parse_scores(out["text"], c)
        except (ValueError, KeyError) as exc:
            last = f"{exc.__class__.__name__}: {str(exc)[:200]} (finish={out.get('finish')}, text={out['text'][:120]!r})"
            continue
        by_system = {row["poems"][p]["system"]: scores[p] for p in POSITIONS}
        rec = {"prompt_id": row["prompt_id"], "rank": row["rank"], "criterion": c.key, "scores": {p: scores[p] for p in POSITIONS},
               "by_system": by_system, "tokens": totals, "cost_usd": cost, "cost_source": source,
               "latency_sec": round(time.time() - t0, 3), "model": getattr(client, "model", ""), "parse_attempts": attempt,
               "time": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
        if c.ranks:
            rec["ranking"] = scores["ranking"]
            rec["ranking_systems"] = [row["poems"][p]["system"] for p in scores["ranking"]]
        return rec
    raise ValueError(f"no valid answer after {max_parse_tries} tries: {last}")


def run_judge(judge_dir: pathlib.Path, client, criteria: list[Criterion], system_prompt: str, n: int, *, workers: int = 8,
              max_cost_usd: float = 0.0, window: int = 0, stop_event: threading.Event | None = None,
              progress_every: int = 25, log=print) -> RunStats:
    """Make every call (prompt, criterion) of the first n map rows that results.jsonl does not have yet. Finished calls are
    appended to results.jsonl as they complete (so a stop keeps all of them). Prompts are taken in sample order, all their
    criteria together, so a partial run leaves whole prompts. Stops (and says why) at the budget, on a fatal API error, or
    when stop_event is set; run again to continue."""
    judge_dir = pathlib.Path(judge_dir)
    rows = read_jsonl(judge_dir / "map.jsonl")
    rows = sorted(rows, key=lambda r: r["rank"])[:n]
    results_path, errors_path = judge_dir / "results.jsonl", judge_dir / "errors.jsonl"
    results = read_jsonl(results_path)
    done = done_keys(results)
    spent = sum(float(r.get("cost_usd") or 0.0) for r in results)
    todo = [(row, c) for row in rows for c in criteria if (row["prompt_id"], c.key) not in done]
    stats = RunStats(done_before=len(done))
    total_calls = len(rows) * len(criteria)
    log(f"judge: {len(rows):,} prompts x {len(criteria)} criteria = {total_calls:,} calls; {total_calls - len(todo):,} already done, "
        f"{len(todo):,} to make" + (f"; spent so far ${spent:.4f}" if spent else ""))
    if not todo:
        return stats
    window = window or max(workers * 3, 8)
    stop_event = stop_event or threading.Event()
    t0 = time.time()
    state = {"fatal": None, "futs": {}, "seen": set()}

    def record(fut, row, c) -> None:
        if fut in state["seen"]:                 # a call is recorded once, also when a stop drains the window
            return
        state["seen"].add(fut)
        try:
            rec = fut.result()
        except FatalAPIError as exc:
            state["fatal"] = exc
            return
        except Exception as exc:
            stats.errors += 1
            append_jsonl(errors_path, {"prompt_id": row["prompt_id"], "criterion": c.key, "error": str(exc)[:500],
                                       "time": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())})
            return
        nonlocal spent
        append_jsonl(results_path, rec)
        stats.made += 1
        stats.cost_usd += float(rec.get("cost_usd") or 0.0)
        spent += float(rec.get("cost_usd") or 0.0)
        stats.input_tokens += rec["tokens"]["input_tokens"]
        stats.output_tokens += rec["tokens"]["output_tokens"]
        if progress_every and stats.made % progress_every == 0:
            rate = stats.made / max(time.time() - t0, 1e-9)
            left = len(todo) - stats.made - stats.errors
            log(f"  {stats.made:,}/{len(todo):,} calls | {rate * 60:.0f}/min | about {left / max(rate, 1e-9) / 60:.0f} min left | "
                f"tokens in/out {stats.input_tokens:,}/{stats.output_tokens:,}" + (f" | ${spent:.4f}" if spent else ""))

    pool = cf.ThreadPoolExecutor(max_workers=workers)
    try:
        for start in range(0, len(todo), window):
            if stop_event.is_set():
                stats.stopped = "stopped"
                break
            if max_cost_usd and spent >= max_cost_usd:
                stats.stopped = f"budget reached (${spent:.4f} of ${max_cost_usd:.2f})"
                break
            state["seen"] = set()
            state["futs"] = {pool.submit(_one_call, client, system_prompt, row, c): (row, c) for row, c in todo[start:start + window]}
            for fut in cf.as_completed(state["futs"]):
                record(fut, *state["futs"][fut])
            state["futs"] = {}
            if state["fatal"]:
                stats.stopped = f"fatal API error: {state['fatal']}"
                break
    except KeyboardInterrupt:
        # the stop button: calls already sent are paid for, so wait for them and keep their results; calls not started are dropped
        stop_event.set()
        stats.stopped = "stopped by you"
        for fut, (row, c) in list(state["futs"].items()):
            if fut.cancel():
                continue
            try:
                fut.exception(timeout=120)
            except Exception:
                pass
            record(fut, row, c)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    log(f"judge: made {stats.made:,} calls this run ({stats.errors} failed)" + (f"; {stats.stopped}" if stats.stopped else ""))
    return stats


# ---------------------------------------------------------------------------------------------- report
def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def _boot_ci(vals: list[float], reps: int, rng: random.Random) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return (float("nan"), float("nan"))
    means = sorted(_mean([vals[rng.randrange(n)] for _ in range(n)]) for _ in range(reps))
    return means[int(0.025 * reps)], means[min(int(0.975 * reps), reps - 1)]


def _sign_flip_p(diffs: list[float], reps: int, rng: random.Random) -> float:
    """Two-sided paired permutation test on the mean difference (random sign flips)."""
    d = [x for x in diffs if x != 0]
    if not d:
        return 1.0
    obs = abs(sum(d))
    hits = sum(1 for _ in range(reps) if abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs)
    return (hits + 1) / (reps + 1)


def _holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def load_scores(judge_dir: pathlib.Path, criteria: list[Criterion]) -> tuple[dict, list[dict]]:
    """({prompt_id: {criterion: result row}} for the prompts with all criteria done, their map rows)."""
    maprows = {r["prompt_id"]: r for r in read_jsonl(pathlib.Path(judge_dir) / "map.jsonl")}
    by: dict[str, dict] = {}
    for r in read_jsonl(pathlib.Path(judge_dir) / "results.jsonl"):
        by.setdefault(r["prompt_id"], {})[r["criterion"]] = r
    keys = {c.key for c in criteria}
    complete = {pid: d for pid, d in by.items() if keys <= set(d) and pid in maprows}
    return complete, [maprows[p] for p in sorted(complete, key=lambda p: maprows[p]["rank"])]


def write_scores_csv(judge_dir: pathlib.Path, criteria: list[Criterion]) -> pathlib.Path:
    """One row per (prompt, criterion, poem): the table to analyse; ids and positions are joined back from the map."""
    complete, maprows = load_scores(judge_dir, criteria)
    path = pathlib.Path(judge_dir) / "scores.csv"
    cols = ["rank", "prompt_id", "meter", "form", "requested_bayts", "bucket", "criterion", "system", "poem_id", "position",
            "n_hemistichs", "score", "overall_rank"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in maprows:
            for c in criteria:
                rec = complete[row["prompt_id"]][c.key]
                for p in POSITIONS:
                    sysname = row["poems"][p]["system"]
                    w.writerow({"rank": row["rank"], "prompt_id": row["prompt_id"], "meter": row["meter"], "form": row["form"],
                                "requested_bayts": row["requested_bayts"], "bucket": row["bucket"], "criterion": c.key,
                                "system": sysname, "poem_id": row["poems"][p]["poem_id"], "position": p,
                                "n_hemistichs": row["poems"][p]["n_hemistichs"], "score": rec["scores"][p],
                                "overall_rank": (rec["ranking"].index(p) + 1) if c.ranks else ""})
    return path


def report(judge_dir: pathlib.Path, criteria: list[Criterion], reps: int = 1000, seed: int = 7) -> str:
    """judge_report.md: calls, tokens and money; mean scores per system and criterion with bootstrap intervals; paired
    differences with Holm-adjusted sign-flip p-values; win rates from the overall ranking; the same on the prompts where all
    three poems have exactly the requested length; position bias; how well the length score agrees with the real count."""
    judge_dir = pathlib.Path(judge_dir)
    complete, maprows = load_scores(judge_dir, criteria)
    allres = read_jsonl(judge_dir / "results.jsonl")
    errs = read_jsonl(judge_dir / "errors.jsonl")
    rng = random.Random(seed)
    L: list[str] = ["# LLM judge: quality of human, released Shaer and verifier-search poems", ""]
    model = next((r.get("model") for r in allres if r.get("model")), "")
    L.append(f"Judge model: `{model}`. {len(maprows):,} prompts with all {len(criteria)} criteria judged; "
             f"{len(allres):,} calls finished, {len(errs)} failed calls logged (they are made again on the next run). "
             "Every call shows the three poems in a seeded, balanced random order; scores are integers 1-5 per poem.")
    tin = sum(r["tokens"]["input_tokens"] for r in allres)
    tout = sum(r["tokens"]["output_tokens"] for r in allres)
    costs = [r["cost_usd"] for r in allres if r.get("cost_usd") is not None]
    L += ["", "## Calls, tokens and money", "",
          "| calls | input tokens | output tokens (incl. thinking) | cost (USD) | mean per call (in / out tokens, USD) |", "|---:|---:|---:|---:|---|"]
    cost_txt = f"{sum(costs):.4f}" if costs else "n/a (set the prices)"
    per = (f"{tin / max(len(allres), 1):.0f} / {tout / max(len(allres), 1):.0f}, "
           + (f"{sum(costs) / len(costs):.5f}" if costs else "n/a"))
    L.append(f"| {len(allres):,} | {tin:,} | {tout:,} | {cost_txt} | {per} |")
    if costs and maprows:
        per_prompt = sum(costs) / max(len(maprows), 1)
        L.append(f"\nAbout ${per_prompt:.4f} per prompt (all {len(criteria)} criteria), i.e. about ${per_prompt * 3481:,.0f} for all 3,481 test prompts.")
    if not maprows:
        L.append("\nNo prompt has all criteria yet.")
        text = "\n".join(L) + "\n"
        (judge_dir / "judge_report.md").write_text(text, encoding="utf-8")
        return text

    def table(sel: list[dict], title: str) -> list[str]:
        out = [f"## {title}", "", f"{len(sel):,} prompts. Mean score (1-5) with 95% bootstrap interval over prompts.", "",
               "| criterion | " + " | ".join(SYSTEM_LABELS[s] for s in SYSTEMS) + " |", "|---|" + "---:|" * len(SYSTEMS)]
        for c in criteria:
            cells = []
            for s in SYSTEMS:
                vals = [float(complete[r["prompt_id"]][c.key]["by_system"][s]) for r in sel]
                lo, hi = _boot_ci(vals, reps, rng)
                cells.append(f"{_mean(vals):.2f} [{lo:.2f}, {hi:.2f}]")
            out.append(f"| {c.label} | " + " | ".join(cells) + " |")
        out += ["", "### Paired differences (points on the 1-5 scale)", "",
                "| criterion | search - Shaer | search - human | Shaer - human |", "|---|---:|---:|---:|"]
        pairs = [("verifier_search", "shaer_released"), ("verifier_search", "human"), ("shaer_released", "human")]
        cells_by = {c.key: [] for c in criteria}
        pvals = {pair: [] for pair in pairs}
        raw: dict = {}
        for pair in pairs:
            for c in criteria:
                d = [float(complete[r["prompt_id"]][c.key]["by_system"][pair[0]] - complete[r["prompt_id"]][c.key]["by_system"][pair[1]])
                     for r in sel]
                lo, hi = _boot_ci(d, reps, rng)
                raw[(pair, c.key)] = (_mean(d), lo, hi, _sign_flip_p(d, reps, rng))
            adj = _holm([raw[(pair, c.key)][3] for c in criteria])
            for c, a in zip(criteria, adj):
                m, lo, hi, _p = raw[(pair, c.key)]
                cells_by[c.key].append(f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]" + (" *" if a < 0.05 else ""))
        for c in criteria:
            out.append(f"| {c.label} | " + " | ".join(cells_by[c.key]) + " |")
        out += ["", "`*` = significant after Holm correction over the criteria (paired sign-flip test, p < 0.05)."]
        return out

    L += [""] + table(maprows, "All sampled prompts")
    exact = [r for r in maprows if all(r["poems"][p]["n_hemistichs"] == r["requested_hemistichs"] for p in POSITIONS)]
    L += ["", f"The sensitivity check below keeps only the {len(exact):,} prompts where all three poems have exactly the requested "
              "number of hemistichs, so that a difference in length cannot explain a difference in score.", ""]
    if exact:
        L += table(exact, "Prompts where all three poems have the exact length")
    ov = next((c for c in criteria if c.ranks), None)
    if ov:
        L += ["", "## Win rates from the overall ranking", "", "Share of prompts where the first system is ranked above the second (95% bootstrap interval).", "",
              "| pair | wins | 95% interval |", "|---|---:|---:|"]
        for a, b in (("verifier_search", "shaer_released"), ("verifier_search", "human"), ("shaer_released", "human")):
            w = [1.0 if complete[r["prompt_id"]][ov.key]["ranking_systems"].index(a) < complete[r["prompt_id"]][ov.key]["ranking_systems"].index(b) else 0.0
                 for r in maprows]
            lo, hi = _boot_ci(w, reps, rng)
            L.append(f"| {SYSTEM_LABELS[a]} over {SYSTEM_LABELS[b]} | {100 * _mean(w):.1f}% | [{100 * lo:.1f}, {100 * hi:.1f}] |")
    L += ["", "## Position bias", "", "Mean score by the label a poem had (it should be near-equal: the order is balanced).", "",
          "| criterion | A | B | C |", "|---|---:|---:|---:|"]
    for c in criteria:
        L.append(f"| {c.label} | " + " | ".join(f"{_mean([complete[r['prompt_id']][c.key]['scores'][p] for r in maprows]):.2f}" for p in POSITIONS) + " |")
    lc = next((c for c in criteria if c.key == "length"), None)
    if lc:
        agree = tot = 0
        for r in maprows:
            for p in POSITIONS:
                d = abs(r["poems"][p]["n_hemistichs"] - r["requested_hemistichs"])
                s = complete[r["prompt_id"]][lc.key]["scores"][p]
                tot += 1
                agree += int((d == 0) == (s == 5))
        L += ["", "## Does the judge count correctly?", "",
              f"The length score is 5 exactly when the poem has the requested number of hemistichs (counted here) in "
              f"{100 * agree / tot:.1f}% of {tot:,} poems. The same check for meter and rhyme needs the verifier's verdicts "
              "(the exported M3/M4 tables); the long table `scores.csv` has the poem ids to join them."]
    text = "\n".join(L) + "\n"
    (judge_dir / "judge_report.md").write_text(text, encoding="utf-8")
    write_scores_csv(judge_dir, criteria)
    return text


# ---------------------------------------------------------------------------------------------- the data
def _first(row: dict, *names, default=None):
    for n in names:
        v = row.get(n)
        if v not in (None, ""):
            return v
    return default


def _text_of(row: dict, *names) -> str:
    v = _first(row, *names, default="")
    return v if isinstance(v, str) else str(v)


def load_sources(shaer_file: pathlib.Path, search_file: pathlib.Path, extra_meta_files: list[pathlib.Path] = (),
                 human_files: list[pathlib.Path] = ()) -> dict:
    """Read the three poem sources and the request facts.

      shaer_file    the released Shaer poems (generations.jsonl of the baseline's E0)
      search_file   the poems the verifier-guided search selected (m4/test/selected/<condition>.jsonl)
      human_files   files whose rows carry `reference_completion` (the human poem); the search and Shaer files are tried first
      extra_meta_files  more files to take request facts from, when a field is missing in the others

    Returns {"poems": {system: {id: raw text}}, "meta": {id: {meter, form, requested_bayts, description}},
             "eligible": [ids with all three poems and all request facts], "report": {...counts of what was missing}}."""
    shaer = {r["id"]: r for r in read_jsonl(shaer_file) if r.get("id") is not None}
    search = {r["id"]: r for r in read_jsonl(search_file) if r.get("id") is not None}
    others = [{r["id"]: r for r in read_jsonl(p) if r.get("id") is not None} for p in [*human_files, *extra_meta_files]]
    sources = [search, shaer, *others]
    poems: dict[str, dict[str, str]] = {s: {} for s in SYSTEMS}
    for pid, r in shaer.items():
        t = _text_of(r, "generated_text", "generation", "completion", "poem")
        if t.strip():
            poems["shaer_released"][pid] = t
    for pid, r in search.items():
        t = _text_of(r, "generated_text", "poem")
        if t.strip():
            poems["verifier_search"][pid] = t
    for src in sources:
        for pid, r in src.items():
            if pid not in poems["human"]:
                t = _text_of(r, "reference_completion", "reference", "human_poem")
                if t.strip():
                    poems["human"][pid] = t
    meta: dict[str, dict] = {}
    missing = {"description": 0, "meter": 0, "requested_bayts": 0}
    for pid in set(search) | set(shaer):
        m = {}
        for src in sources:
            r = src.get(pid)
            if not r:
                continue
            m.setdefault("meter", _first(r, "base_meter", "meter_target", "requested_meter"))
            m.setdefault("form", _first(r, "form"))
            if m.get("requested_bayts") in (None, ""):
                rb = _first(r, "requested_bayts")
                if rb is None and _first(r, "requested_num_lines") is not None:
                    rb = int(_first(r, "requested_num_lines")) // 2
                m["requested_bayts"] = rb
            if not m.get("description"):
                m["description"] = _first(r, "enhanced_description", "description", default="")
            if m.get("meter") and m.get("requested_bayts") not in (None, "") and m.get("description"):
                break
        meta[pid] = m
    eligible = []
    for pid in sorted(set(poems["human"]) & set(poems["shaer_released"]) & set(poems["verifier_search"])):
        m = meta.get(pid) or {}
        for k in missing:
            if m.get(k) in (None, ""):
                missing[k] += 1
        if m.get("meter") and m.get("requested_bayts") not in (None, "") and m.get("description"):
            try:
                m["requested_bayts"] = int(m["requested_bayts"])
            except (TypeError, ValueError):
                continue
            eligible.append(pid)
    return {"poems": poems, "meta": {p: meta[p] for p in eligible}, "eligible": eligible,
            "report": {"human": len(poems["human"]), "shaer_released": len(poems["shaer_released"]),
                       "verifier_search": len(poems["verifier_search"]), "with_all_three": len(set(poems["human"]) & set(poems["shaer_released"]) & set(poems["verifier_search"])),
                       "eligible": len(eligible), "missing_request_facts": missing}}


def prepare_map(judge_dir: pathlib.Path, src: dict, n: int, *, seed: int, model: str, log=print) -> list[dict]:
    """Make map.jsonl hold the first n prompts of the sample order (adding rows, never changing existing ones) and return them.
    The stored seed and systems must match: another seed would give another sample and another poem order."""
    judge_dir = pathlib.Path(judge_dir)
    judge_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = judge_dir / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        if old.get("seed") != seed or tuple(old.get("systems", SYSTEMS)) != SYSTEMS:
            raise ValueError(f"judge/config.json says seed={old.get('seed')} systems={old.get('systems')}, but this run uses seed={seed}: "
                             "a different seed is a different sample and poem order, so its calls could not be mixed with the "
                             "finished ones. Use the same seed, or move the judge folder away for a new study.")
    order = sample_order(src["meta"], seed)
    existing = sorted(read_jsonl(judge_dir / "map.jsonl"), key=lambda r: r["rank"])
    for r in existing:
        if r["rank"] >= len(order) or order[r["rank"]] != r["prompt_id"]:
            raise ValueError("the stored map does not match the sample order of the current data (a source file changed?): "
                             f"rank {r['rank']} was {r['prompt_id']!r}. Nothing was changed.")
    want = min(n, len(order))
    if len(existing) < want:
        new = build_map_rows(order, len(existing), want, src["meta"], src["poems"], seed)
        with open(judge_dir / "map.jsonl", "a", encoding="utf-8") as f:
            for r in new:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log(f"map: {len(existing):,} prompts were there, {len(new):,} added (now {len(existing) + len(new):,} of {len(order):,} eligible)")
    else:
        log(f"map: {len(existing):,} prompts already prepared (asked for {want:,})")
    cfg_path.write_text(json.dumps({"seed": seed, "systems": list(SYSTEMS), "model": model, "version": __version__,
                                    "eligible_prompts": len(order)}, indent=1), encoding="utf-8")
    return sorted(read_jsonl(judge_dir / "map.jsonl"), key=lambda r: r["rank"])[:want]
