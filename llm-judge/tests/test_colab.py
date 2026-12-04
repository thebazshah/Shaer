"""The judge's stop / resume through the Drive mirror: Drive is a plain folder here (the stand-in of the other notebooks' tests)."""
import json
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import judge_colab as jcol  # noqa: E402
import judge_core as jc  # noqa: E402
import pv_colab as pv  # noqa: E402
import shaer_colab as sc  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_judge import FakeClient  # noqa: E402


@pytest.fixture
def pvc(tmp_path, monkeypatch):
    monkeypatch.setenv("PV_MIRROR", "1")
    monkeypatch.setenv("PV_LOCAL_ROOT", str(tmp_path / "vm"))
    monkeypatch.setattr(pv, "_API_FACTORY", lambda: sc._LocalFolderAPI("/"))
    monkeypatch.setattr(sc, "flush_drive", lambda remount=True: True)
    monkeypatch.setattr(pv, "_ACTIVE", None)
    monkeypatch.setattr(pv, "_ON_DRIVE", {})
    base = tmp_path / "MyDrive"
    n, meters = 30, ["الطويل", "الكامل", "البسيط"]
    search, e0 = [], []
    for i in range(n):
        b = [1, 2, 5][i % 3]
        common = {"id": f"p{i:03d}", "base_meter": meters[i % 3], "form": "تام", "requested_bayts": b, "enhanced_description": f"وصف {i}"}
        search.append(dict(common, generated_text="\n".join(f"بحث {k}" for k in range(2 * b)),
                           reference_completion="\n".join(f"إنسان {k}" for k in range(2 * b))))
        e0.append(dict(common, generated_text="\n".join(f"شاعر {k}" for k in range(2 * b))))
    sel = base / "shaer-prosody" / "m4" / "test" / "selected"
    sel.mkdir(parents=True)
    (sel / "i2_k1_r8__i2_search.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in search), encoding="utf-8")
    (sel / "i1_n16__i1_best_of_4.jsonl").write_text("{}\n", encoding="utf-8")
    e0d = base / "shaer-repro-yehia" / "runs" / "e0"
    e0d.mkdir(parents=True)
    (e0d / "generations.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in e0), encoding="utf-8")
    return pv.PVConfig(sc_cfg=None, drive_base=str(base))


def test_sources_are_found_and_condition_must_be_unambiguous(pvc):
    data = jcol.check_data(pvc, "i2_k1_r8", n=10)
    assert data["report"]["eligible"] == 30
    with pytest.raises(ValueError):
        jcol.find_sources(pvc, "__")                       # matches both files
    with pytest.raises(FileNotFoundError):
        jcol.find_sources(pvc, "nothing_here")


def test_run_uploads_stops_and_resumes_in_a_new_session(pvc, tmp_path):
    client = FakeClient()
    st = jcol.run(pvc, client, n=4, search_condition="i2_k1_r8", workers=3)
    assert st.made == 4 * 3
    drive = pvc.drive_root / jcol.JUDGE_FOLDER
    assert len(jc.read_jsonl(drive / "results.jsonl")) == 12 and len(jc.read_jsonl(drive / "map.jsonl")) == 4
    shutil.rmtree(pvc.root.parent, ignore_errors=True)       # a new Colab VM: empty disk, Drive keeps the files
    pv._ON_DRIVE.clear()
    c2 = FakeClient()
    st = jcol.run(pvc, c2, n=4, search_condition="i2_k1_r8", workers=3)
    assert c2.calls == 0                                     # nothing is judged twice, also after a new session
    c3 = FakeClient()
    st = jcol.run(pvc, c3, n=7, search_condition="i2_k1_r8", workers=3)      # N grows: only the 3 new prompts
    assert st.made == 3 * 3 and c3.calls == 9
    assert len(jc.read_jsonl(drive / "results.jsonl")) == 7 * 3


def test_stop_uploads_everything_then_resumes(pvc, monkeypatch):
    # the stop button raises in the main thread: simulate it by interrupting as_completed after the first results
    real = jc.cf.as_completed

    def boom(futs):
        it = real(futs)
        for k, f in enumerate(it):
            yield f
            if k == 2:
                raise KeyboardInterrupt
    monkeypatch.setattr(jc.cf, "as_completed", boom)
    with pytest.raises(KeyboardInterrupt):
        jcol.run(pvc, FakeClient(), n=3, search_condition="i2_k1_r8", workers=2)
    monkeypatch.undo()
    drive = pvc.drive_root / jcol.JUDGE_FOLDER
    saved = len(jc.read_jsonl(drive / "results.jsonl"))
    assert saved >= 3                                          # what was written is on Drive after the stop
    st = jcol.run(pvc, FakeClient(), n=3, search_condition="i2_k1_r8", workers=2)
    assert saved + st.made == 3 * 3


def test_report_is_written_to_drive(pvc):
    jcol.run(pvc, FakeClient(), n=6, search_condition="i2_k1_r8", workers=3)
    jcol.report(pvc, reps=50)
    assert (pvc.drive_root / jcol.JUDGE_FOLDER / "judge_report.md").exists() and (pvc.drive_root / jcol.JUDGE_FOLDER / "scores.csv").exists()


def test_older_judge_folder_is_never_touched(pvc):
    old = pvc.drive_root / "judge"
    old.mkdir(parents=True)
    (old / "results.jsonl").write_text('{"prompt_id": "x", "criterion": "meter"}\n', encoding="utf-8")
    before = (old / "results.jsonl").read_bytes()
    jcol.run(pvc, FakeClient(), n=3, search_condition="i2_k1_r8", workers=2)
    assert jcol.JUDGE_FOLDER != "judge" and (pvc.drive_root / jcol.JUDGE_FOLDER / "results.jsonl").exists()
    assert (old / "results.jsonl").read_bytes() == before and sorted(p.name for p in old.iterdir()) == ["results.jsonl"]
