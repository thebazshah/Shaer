import json
import pathlib
import sys
import threading

import pytest

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import judge_core as jc  # noqa: E402

PROMPTS = HERE.parent / "evaluation" / "judge_prompts_v2_strict.yaml"


@pytest.fixture(scope="module")
def crit():
    return jc.load_criteria(PROMPTS)


def make_data(n=60):
    meters = ["الطويل", "الكامل", "البسيط"]
    meta, poems = {}, {s: {} for s in jc.SYSTEMS}
    for i in range(n):
        pid = f"p{i:04d}"
        b = [1, 2, 5, 9, 15][i % 5]
        meta[pid] = {"meter": meters[i % 3], "form": "تام", "requested_bayts": b, "description": f"وصف {i}"}
        for s in jc.SYSTEMS:
            word = {"human": "إنسان", "shaer_released": "شاعر", "verifier_search": "بحث"}[s]
            poems[s][pid] = "\n".join(f"شَطرٌ {word} {'ا' * (k + 1)} {'ب' * (i % 7 + 1)}،" for k in range(2 * b))
    return meta, poems


class FakeClient:
    model = "fake"
    thinking_level = "MEDIUM"

    def __init__(self, fail_on=None):
        self.calls = 0
        self.lock = threading.Lock()
        self.fail_on = fail_on or set()

    def call(self, system, user, schema, max_output_tokens=None):
        with self.lock:
            self.calls += 1
        text = self.answer(user, schema) if hasattr(self, "answer") else json.dumps({k: 3 for k in schema["properties"]})
        return {"text": text, "usage": {"input_tokens": 1000, "output_tokens": 20, "thinking_tokens": 0, "cached_tokens": 0, "total_tokens": 1020},
                "cost_usd": 0.001, "cost_source": "x", "finish": "STOP", "latency_sec": 0.01, "attempts": 1}


def test_thirteen_criteria_and_base_text_is_verbatim(crit):
    criteria, system = crit
    assert len(criteria) == 13
    assert [c.group for c in criteria].count("shaer") == 5
    assert [c.group for c in criteria].count("prosody") == 3
    assert [c.group for c in criteria].count("added") == 5
    import yaml
    base = yaml.safe_load(PROMPTS.read_text(encoding="utf-8"))
    for c in criteria[:5]:
        tpl = base["metrics"][c.key]["user_template"]
        stripped = tpl.replace("Important:\n      Do not judge meter, rhyme consistency, or line-count adherence.\n\n", "")
        assert c.body.replace("\n", " ").split() == stripped[stripped.index("Metric:"):stripped.index("Return:")].split()   # the base text, unchanged
        assert "Do not judge meter" not in c.body
    assert "Return valid JSON only in this exact format" not in system
    assert "A score of 5 should be rare" in system and "ONE poem" in system and "independently" in system


def test_normalisation_is_identical_across_sources():
    a = "قِفَا نَبكِ مِن ذِكرَى حَبِيبٍ وَمَنزِلِ،"
    b = "قفا نبك من ذكرى حبيب ومنزل"
    c = "1. قفـا نبك من ذكرى حبيب ومنزل !!"
    assert jc.normalize_hemistich(a) == jc.normalize_hemistich(b) == jc.normalize_hemistich(c) == b
    assert jc.normalize_hemistich("ٱلْكِتَابُ ok 12") == "الكتاب"
    assert jc.split_hemistichs("أ ب\n\n  \n،،\nج د\r\nه و") == ["أ ب", "ج د", "ه و"]
    assert jc.format_poem(["أ", "ب", "ج"]) == "1. أ — ب\n2. ج"


def test_sample_order_is_nested_and_stratified():
    meta, _ = make_data(300)
    o1 = jc.sample_order(meta, 2026)
    assert sorted(o1) == sorted(meta)
    assert jc.sample_order(meta, 2026) == o1                  # deterministic
    assert jc.sample_order(meta, 7) != o1
    first = o1[:60]
    strata = {}
    for pid in meta:
        strata.setdefault((meta[pid]["meter"], jc.bucket_of(meta[pid]["requested_bayts"])), []).append(pid)
    for ids in strata.values():                               # proportional to within about one prompt
        share = len(ids) / len(meta) * 60
        got = sum(1 for p in first if p in set(ids))
        assert abs(got - share) <= 2


def test_permutations_are_balanced_and_independent_of_n():
    seed = 2026
    perms = [jc.permutation_for(r, seed) for r in range(60)]
    for b in range(10):
        assert len(set(perms[b * 6:(b + 1) * 6])) == 6        # each block of six uses all six orders
    for pos in range(3):
        counts = {s: sum(1 for p in perms if p[pos] == s) for s in jc.SYSTEMS}
        assert set(counts.values()) == {20}
    assert [jc.permutation_for(r, seed) for r in range(60)] == perms


def test_map_ids_and_hidden_system(tmp_path):
    meta, poems = make_data(30)
    src = {"meta": meta, "poems": poems, "eligible": sorted(meta)}
    rows = jc.prepare_map(tmp_path, src, 12, seed=2026, model="m", log=lambda *a: None)
    criteria, system = jc.load_criteria(PROMPTS)
    assert len(rows) == 12
    for r in rows:
        assert sorted(r["order"]) == sorted(jc.SYSTEMS)
        for sy in jc.SYSTEMS:
            assert r["poems"][sy]["poem_id"] == f"{r['prompt_id']}:{sy}"
            seen = jc.build_user_prompt(criteria, r, sy) + system      # the judge never sees a system name or a poem id
            for other in jc.SYSTEMS:
                assert other not in seen
            assert r["prompt_id"] not in seen


def test_prompt_has_one_poem_and_all_criteria(crit):
    criteria, _ = crit
    meta, poems = make_data(5)
    row = jc.build_map_rows(jc.sample_order(meta, 1), 0, 1, meta, poems, 1)[0]
    texts = {sy: jc.build_user_prompt(criteria, row, sy) for sy in jc.SYSTEMS}
    assert len(set(texts.values())) == 3
    for sy, t in texts.items():
        assert t.count("Poem:\n") == 1 and row["poems"][sy]["text"] in t
        for other in jc.SYSTEMS:
            if other != sy:
                assert row["poems"][other]["text"] not in t           # only this poem is sent
        for i, c in enumerate(criteria, 1):
            assert f"### Criterion {i} of 13 (JSON key: {c.key})" in t and c.body in t
        assert "Input description" in t and "Requested meter" in t and "Requested length" in t
        assert "ranking" not in t.lower() and "Poem A" not in t
        assert t.rstrip().endswith("}") and '"overall": <integer 1-5>' in t
    sch = jc.response_schema(criteria)
    assert list(sch["properties"]) == [c.key for c in criteria] and sch["required"] == [c.key for c in criteria]


def test_parse_scores(crit):
    criteria, _ = crit
    good = {c.key: 3 for c in criteria}
    assert jc.parse_scores(json.dumps(good), criteria) == good
    assert jc.parse_scores("```json\n" + json.dumps(dict(good, meter=5)) + "\n```", criteria)["meter"] == 5
    for bad in (dict(good, meter=6), dict(good, meter=0), dict(good, meter=2.5), dict(good, meter="4"), dict(good, meter=True),
                {k: v for k, v in good.items() if k != "overall"}):
        with pytest.raises(ValueError):
            jc.parse_scores(json.dumps(bad), criteria)
    with pytest.raises(ValueError):
        jc.parse_scores("[1, 2]", criteria)


def test_usage_and_cost():
    resp = {"usageMetadata": {"promptTokenCount": 2000, "candidatesTokenCount": 30, "thoughtsTokenCount": 70, "totalTokenCount": 2100}}
    u = jc.extract_usage(resp)
    assert (u.input_tokens, u.output_tokens, u.thinking_tokens, u.total_tokens) == (2000, 100, 70, 2100)
    cost, src = jc.extract_cost(resp, u, 1.0, 10.0)
    assert cost == pytest.approx((2000 * 1.0 + 100 * 10.0) / 1e6) and "price" in src
    assert jc.extract_cost(resp, u, None, None) == (None, "no prices set")
    cost, src = jc.extract_cost({"usageMetadata": {"costUsd": 0.5}}, u, None, None)
    assert cost == 0.5 and "reported" in src


def test_run_skips_done_and_grows_n(tmp_path, crit):
    criteria, system = crit
    meta, poems = make_data(60)
    src = {"meta": meta, "poems": poems, "eligible": sorted(meta)}
    jc.prepare_map(tmp_path, src, 5, seed=2026, model="m", log=lambda *a: None)
    c1 = FakeClient()
    st = jc.run_judge(tmp_path, c1, criteria, system, 5, workers=4, log=lambda *a: None)
    assert st.made == 5 * 3 and c1.calls == 15                  # one call per poem
    c2 = FakeClient()                                           # same N again: nothing is judged twice
    st = jc.run_judge(tmp_path, c2, criteria, system, 5, workers=4, log=lambda *a: None)
    assert st.made == 0 and c2.calls == 0
    jc.prepare_map(tmp_path, src, 8, seed=2026, model="m", log=lambda *a: None)     # N grows: only the 3 new prompts
    c3 = FakeClient()
    st = jc.run_judge(tmp_path, c3, criteria, system, 8, workers=4, log=lambda *a: None)
    assert st.made == 3 * 3 and c3.calls == 9
    res = jc.read_jsonl(tmp_path / "results.jsonl")
    ids = [r["poem_id"] for r in res]
    assert len(ids) == len(set(ids)) == 8 * 3
    assert all(set(r["scores"]) == {c.key for c in criteria} and r["tokens"]["input_tokens"] == 1000 for r in res)
    first5 = {r["prompt_id"] for r in jc.read_jsonl(tmp_path / "map.jsonl")[:5]}
    assert {r["prompt_id"] for r in res[:15]} == first5         # the first run's prompts are the first of the longer one


def test_resume_after_stop_and_half_written_line(tmp_path, crit):
    criteria, system = crit
    meta, poems = make_data(20)
    src = {"meta": meta, "poems": poems, "eligible": sorted(meta)}
    jc.prepare_map(tmp_path, src, 8, seed=2026, model="m", log=lambda *a: None)
    ev = threading.Event()
    class Stopper(FakeClient):
        def call(self, *a):
            out = super().call(*a)
            if self.calls >= 6:
                ev.set()
            return out
    st = jc.run_judge(tmp_path, Stopper(), criteria, system, 8, workers=2, window=4, stop_event=ev, log=lambda *a: None)
    assert st.stopped == "stopped" and 6 <= st.made < 24
    with open(tmp_path / "results.jsonl", "a", encoding="utf-8") as f:
        f.write('{"poem_id": "broken')                            # a line cut by a stop
    done_before = len(jc.read_jsonl(tmp_path / "results.jsonl"))
    st2 = jc.run_judge(tmp_path, FakeClient(), criteria, system, 8, workers=2, log=lambda *a: None)
    assert done_before + st2.made == 24


def test_errors_are_logged_and_retried_next_run(tmp_path, crit):
    criteria, system = crit
    meta, poems = make_data(10)
    src = {"meta": meta, "poems": poems, "eligible": sorted(meta)}
    rows = jc.prepare_map(tmp_path, src, 2, seed=2026, model="m", log=lambda *a: None)
    bad_text = rows[0]["poems"]["human"]["text"]

    class Bad(FakeClient):
        def answer(self, user, schema):
            return "not json" if bad_text in user else json.dumps({k: 3 for k in schema["properties"]})
    st = jc.run_judge(tmp_path, Bad(), criteria, system, 2, workers=2, log=lambda *a: None)
    assert st.errors == 1 and st.made == 5
    err = jc.read_jsonl(tmp_path / "errors.jsonl")
    assert len(err) == 1 and err[0]["poem_id"] == rows[0]["poems"]["human"]["poem_id"]
    st2 = jc.run_judge(tmp_path, FakeClient(), criteria, system, 2, workers=2, log=lambda *a: None)
    assert st2.made == 1                                        # only the failed poem is made again


def test_budget_stops_and_fatal_error_stops(tmp_path, crit):
    criteria, system = crit
    meta, poems = make_data(10)
    src = {"meta": meta, "poems": poems, "eligible": sorted(meta)}
    jc.prepare_map(tmp_path, src, 6, seed=2026, model="m", log=lambda *a: None)
    st = jc.run_judge(tmp_path, FakeClient(), criteria, system, 6, workers=2, window=4, max_cost_usd=0.005, log=lambda *a: None)
    assert "budget" in st.stopped and st.cost_usd >= 0.005

    class Fatal(FakeClient):
        def call(self, *a):
            raise jc.FatalAPIError("HTTP 403: bad key")
    st2 = jc.run_judge(tmp_path, Fatal(), criteria, system, 6, workers=2, log=lambda *a: None)
    assert "fatal" in st2.stopped


def test_old_map_layout_is_refused(tmp_path):
    meta, poems = make_data(10)
    src = {"meta": meta, "poems": poems, "eligible": sorted(meta)}
    (tmp_path / "map.jsonl").write_text(json.dumps({"rank": 0, "prompt_id": "x", "poems": {"A": {}, "B": {}, "C": {}}}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="older version"):
        jc.prepare_map(tmp_path, src, 3, seed=2026, model="m", log=lambda *a: None)


def test_seed_change_is_refused(tmp_path):
    meta, poems = make_data(10)
    src = {"meta": meta, "poems": poems, "eligible": sorted(meta)}
    jc.prepare_map(tmp_path, src, 3, seed=2026, model="m", log=lambda *a: None)
    with pytest.raises(ValueError):
        jc.prepare_map(tmp_path, src, 3, seed=5, model="m", log=lambda *a: None)


def test_gemini_client_payload_and_http_handling():
    class Resp:
        def __init__(self, code, body=None, headers=None, text=""):
            self.status_code, self._b, self.headers, self.text = code, body, headers or {}, text
        def json(self):
            return self._b
    seq = [Resp(429, headers={"Retry-After": "0"}, text="slow"),
           Resp(200, {"candidates": [{"content": {"parts": [{"text": '{"A":1}'}]}, "finishReason": "STOP"}],
                      "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 12, "totalTokenCount": 512}})]
    class Sess:
        def __init__(self): self.sent = []
        def post(self, url, headers, json, timeout):
            self.sent.append((url, headers, json))
            return seq.pop(0)
    s = Sess()
    cl = jc.GeminiClient("KEY", "gemini-4-hydrogen", price_in=1.0, price_out=4.0, session=s, extra_generation_config={"thinkingConfig": {"thinkingLevel": "low"}})
    out = cl.call("sys", "user", {"type": "OBJECT"})
    assert out["usage"]["input_tokens"] == 500 and out["usage"]["output_tokens"] == 12
    assert out["cost_usd"] == pytest.approx((500 * 1.0 + 12 * 4.0) / 1e6)
    url, headers, body = s.sent[-1]
    assert url.endswith("/models/gemini-4-hydrogen:generateContent") and headers["x-goog-api-key"] == "KEY"
    assert body["generationConfig"]["temperature"] == 0.0 and body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    bad = jc.GeminiClient("KEY", session=type("S", (), {"post": lambda self, *a, **k: Resp(403, text="denied")})())
    with pytest.raises(jc.FatalAPIError):
        bad.call("s", "u", {})
    with pytest.raises(jc.FatalAPIError):
        jc.GeminiClient("")


def test_report_and_csv(tmp_path, crit):
    criteria, system = crit
    meta, poems = make_data(40)
    src = {"meta": meta, "poems": poems, "eligible": sorted(meta)}
    jc.prepare_map(tmp_path, src, 12, seed=2026, model="m", log=lambda *a: None)
    jc.run_judge(tmp_path, FakeClient(), criteria, system, 12, workers=3, log=lambda *a: None)
    text = jc.report(tmp_path, criteria, reps=100)
    assert "12 prompts with all three poems judged" in text and "Win rates" in text
    assert "Position bias" not in text and "per prompt (its 3 poems" in text and "position of a criterion" in text
    assert "| Overall quality | 3.00 [3.00, 3.00]" in text
    assert (tmp_path / "scores.csv").exists() and (tmp_path / "judge_report.md").exists()
    rows = (tmp_path / "scores.csv").read_text(encoding="utf-8-sig").splitlines()
    assert len(rows) == 1 + 12 * 3 * 13


def test_load_sources(tmp_path):
    def w(name, rows):
        p = tmp_path / name
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        return p
    sh = w("shaer.jsonl", [{"id": "a", "generated_text": "x\ny", "base_meter": "الطويل", "form": "تام", "requested_bayts": 1,
                            "enhanced_description": "d"}, {"id": "b", "generated_text": "x\ny"}])
    se = w("search.jsonl", [{"id": "a", "generated_text": "u\nv", "reference_completion": "h1\nh2", "base_meter": "الطويل",
                             "requested_bayts": 1, "enhanced_description": "d"},
                            {"id": "c", "generated_text": "u\nv", "reference_completion": "h1\nh2"}])
    out = jc.load_sources(sh, se)
    assert out["eligible"] == ["a"] and out["report"]["with_all_three"] == 1
    assert out["poems"]["human"]["a"] == "h1\nh2" and out["meta"]["a"]["requested_bayts"] == 1


def test_stop_button_keeps_calls_already_sent(tmp_path, crit, monkeypatch):
    criteria, system = crit
    meta, poems = make_data(10)
    src = {"meta": meta, "poems": poems, "eligible": sorted(meta)}
    jc.prepare_map(tmp_path, src, 3, seed=2026, model="m", log=lambda *a: None)
    real = jc.cf.as_completed

    def boom(futs):
        it = real(futs)
        yield next(it)
        raise KeyboardInterrupt
    monkeypatch.setattr(jc.cf, "as_completed", boom)
    with pytest.raises(KeyboardInterrupt):
        jc.run_judge(tmp_path, FakeClient(), criteria, system, 3, workers=2, window=6, log=lambda *a: None)
    monkeypatch.undo()
    n_saved = len(jc.read_jsonl(tmp_path / "results.jsonl"))
    assert n_saved >= 1                                            # in-flight calls were written, not lost
    st = jc.run_judge(tmp_path, FakeClient(), criteria, system, 3, workers=2, log=lambda *a: None)
    assert n_saved + st.made == 3 * 3


def test_criterion_order_is_shuffled_stable_and_stored(tmp_path, crit):
    criteria, system = crit
    keys = [c.key for c in criteria]
    o1 = [c.key for c in jc.criteria_order(criteria, "p1:human", 2026)]
    assert sorted(o1) == sorted(keys) and o1 != keys
    assert o1 == [c.key for c in jc.criteria_order(criteria, "p1:human", 2026)]          # stable
    orders = {tuple(c.key for c in jc.criteria_order(criteria, f"p{i}:human", 2026)) for i in range(30)}
    assert len(orders) > 20                                                              # differs between poems
    first = {c.key: 0 for c in criteria}
    for i in range(1300):
        first[jc.criteria_order(criteria, f"q{i}:x", 2026)[0].key] += 1
    assert min(first.values()) > 50                                                      # no criterion favoured as the first one
    meta, poems = make_data(10)
    src = {"meta": meta, "poems": poems, "eligible": sorted(meta)}
    jc.prepare_map(tmp_path, src, 3, seed=2026, model="m", log=lambda *a: None)
    jc.run_judge(tmp_path, FakeClient(), criteria, system, 3, workers=2, log=lambda *a: None)
    res = {r["poem_id"]: r for r in jc.read_jsonl(tmp_path / "results.jsonl")}
    tr = {t["poem_id"]: t for t in jc.read_jsonl(tmp_path / "transcripts.jsonl")}
    assert set(res) == set(tr) and len(res) == 9
    for pid, r in res.items():
        assert r["criteria_order"] == [c.key for c in jc.criteria_order(criteria, pid, 2026)]
        t = tr[pid]
        assert "_transcript" not in r
        assert t["system_prompt"] == system and json.loads(t["attempts"][0]["text"]) == {k: 3 for k in keys}
        heads = [f"(JSON key: {k})" for k in r["criteria_order"]]                         # the prompt shows exactly the stored order
        pos = [t["user_prompt"].index(h) for h in heads]
        assert pos == sorted(pos)


def test_failed_call_keeps_raw_answers_in_errors(tmp_path, crit):
    criteria, system = crit
    meta, poems = make_data(5)
    src = {"meta": meta, "poems": poems, "eligible": sorted(meta)}
    jc.prepare_map(tmp_path, src, 1, seed=2026, model="m", log=lambda *a: None)

    class Junk(FakeClient):
        def answer(self, user, schema):
            return "oops"
    st = jc.run_judge(tmp_path, Junk(), criteria, system, 1, workers=2, log=lambda *a: None)
    assert st.errors == 3
    err = jc.read_jsonl(tmp_path / "errors.jsonl")
    assert len(err) == 3 and all([a["text"] for a in e["attempts"]] == ["oops"] * 3 for e in err)


def test_truncated_answers_are_retried_with_more_room_and_a_failing_run_stops(tmp_path, crit):
    criteria, system = crit
    meta, poems = make_data(40)
    src = {"meta": meta, "poems": poems, "eligible": sorted(meta)}
    jc.prepare_map(tmp_path, src, 30, seed=2026, model="m", log=lambda *a: None)

    class Thinker(FakeClient):                      # the thinking model: answers only if it is given enough room
        max_output_tokens = 2048
        limits = []

        def call(self, system, user, schema, max_output_tokens=None):
            out = super().call(system, user, schema, max_output_tokens)
            self.limits.append(max_output_tokens or self.max_output_tokens)
            if (max_output_tokens or self.max_output_tokens) < 8192:
                out.update(text="", finish="MAX_TOKENS", usage=dict(out["usage"], output_tokens=2048, thinking_tokens=2048))
            return out
    cl = Thinker()
    st = jc.run_judge(tmp_path, cl, criteria, system, 2, workers=1, log=lambda *a: None)
    assert st.errors == 0 and st.made == 6                      # 2048 -> 4096 -> 8192 worked on the third try
    assert cl.limits[:3] == [2048, 4096, 8192]

    class Never(FakeClient):
        def call(self, *a):
            out = super().call(*a)
            out.update(text="", finish="MAX_TOKENS")
            return out
    logs = []
    st2 = jc.run_judge(tmp_path, Never(), criteria, system, 30, workers=2, window=4, log=logs.append)
    assert "in a row failed" in st2.stopped and st2.errors < 30 * 3 and st2.made == 0
    assert any("failed" in l and "MAX_TOKENS" in l for l in logs)        # the first errors are printed
    err = jc.read_jsonl(tmp_path / "errors.jsonl")
    assert err and err[0]["cost_usd"] is not None and len(err[0]["attempts"]) == 3


def test_thinking_level_goes_into_the_request():
    assert jc.thinking_config("medium") == {"thinkingConfig": {"thinkingLevel": "MEDIUM"}}
    assert jc.thinking_config(None) == {}
    with pytest.raises(ValueError):
        jc.thinking_config("middle")
    cl = jc.GeminiClient("K", extra_generation_config=jc.thinking_config("MEDIUM"))
    assert cl.thinking_level == "MEDIUM"
    body = cl.payload("s", "u", {"type": "OBJECT"})
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MEDIUM"}
    assert body["generationConfig"]["maxOutputTokens"] == 16384


def test_thinking_level_is_saved_and_a_change_is_flagged(tmp_path):
    meta, poems = make_data(10)
    src = {"meta": meta, "poems": poems, "eligible": sorted(meta)}
    jc.prepare_map(tmp_path, src, 2, seed=2026, model="m", log=lambda *a: None, extra={"thinking_level": "MEDIUM"})
    assert json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))["thinking_level"] == "MEDIUM"
    logs = []
    jc.prepare_map(tmp_path, src, 2, seed=2026, model="m", log=logs.append, extra={"thinking_level": "LOW"})
    assert any("thinking_level" in l and "MEDIUM" in l for l in logs)
