"""Exercise the local Streamlit workflow with isolated workspace storage."""

from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from streamlit.testing.v1 import AppTest

from src.review import Decision
from src.workspace import Workspace, bundle

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "tests/fixtures/pos_mg_road.csv"


def test_sample_review_and_exports(tmp_path, monkeypatch):
    space = Workspace(tmp_path)
    monkeypatch.setattr("src.workspace.Workspace", lambda root: space)
    ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    next(button for button in ui.button if button.label == "Run sample").click().run()
    assert not ui.exception and not ui.error
    first, = space.history()
    assert first["verdict"] == "PARTIAL" and first["rows"] == 6
    original = tmp_path / first["id"] / "result"
    saved = (original / "report.json").read_bytes()
    scores = json.loads(saved)["2_quality_scores"]
    revised = scores["data_quality"]
    assert revised["before"]["denominators"]["H"] == [1, 4]
    assert revised["after"]["denominators"]["H"] == [3, 4]
    # Currency text is parseable by the verifier but fails the new formatting check.
    assert revised["before"]["denominators"]["V"][0] == scores["before_denominators"]["V"][0] - 1
    assert revised["before"]["record_counts"] == revised["after"]["record_counts"] == [2, 6]
    assert len(json.loads((original / "coordinates.json").read_text())) == 5
    ui.run()
    assert len(space.history()) == 1
    for select in ui.selectbox:
        select.select(next(x for x in select.options if x.startswith(("DMY", "Approve"))))
    next(b for b in ui.button if b.label == "Apply decisions and verify").click().run()
    assert not ui.exception and not ui.error
    verified, prior = space.history()
    assert verified["parent"] == prior["id"] == first["id"]
    assert verified["verdict"] == "VERIFIED"
    assert saved == (original / "report.json").read_bytes()
    with ZipFile(BytesIO(bundle(tmp_path / verified["id"] / "result"))) as archive:
        files = archive.namelist()
        assert {"report.json", "unresolved.json", "audit.csv", "cleaned-verified/orders.csv"} <= set(files)
        assert any(name.endswith("/orders.parquet") for name in files)
        assert not any("sqlite" in name or "raw/" in name for name in files)
    next(b for b in ui.button if b.label == "Run history").click().run()
    assert len([b for b in ui.button if b.label == "Open"]) == 2


def test_idempotency_and_source_change(tmp_path):
    space = Workspace(tmp_path)
    inputs = [(SAMPLE.name, SAMPLE.read_bytes())]
    first = space.start(inputs, "abc", rules=True)
    assert first == space.start(inputs, "abc", rules=True)
    job, = space.history()
    raw = tmp_path / first / "raw" / SAMPLE.name
    assert raw.read_bytes() == SAMPLE.read_bytes()
    raw.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        space.revise(job, [Decision("test", "reject")])
    assert len(space.history()) == 1


@pytest.mark.parametrize("files", [[("../file.csv", b"data")], [("file.csv", b"")],
                                   [("bad.joblib", b"x")], [("a.csv", b"x"), ("A.csv", b"y")]])
def test_reject_unsafe_uploads(tmp_path, files):
    space = Workspace(tmp_path)
    with pytest.raises(ValueError):
        space.start(files, "token")
    assert not space.history()
