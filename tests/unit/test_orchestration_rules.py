"""Check router constraints and deterministic DAG scheduling."""

from dataclasses import asdict

import numpy as np
import pytest

from src.contracts import Issue, Task
from src.detect import write_document
from src.profile import Settings
from src.router import CONTEXT, Router, RouterModel
from src.scheduler import schedule
from training.router import train
from training.router_pos_benchmark import _case, evaluate


def _issue(identifier: str, code: str) -> Issue:
    return Issue(id=identifier, snapshot="s", code=code, table="orders", row_ids=["r"],
                 column="status", evidence={}, score=0.8)


def _task(worker: str, *, suffix: str = "", depends: list[str] | None = None) -> Task:
    return Task(task_id=worker + suffix, worker_id=worker, snapshot="s",
                issue_ids=[worker + suffix + "-issue"], depends_on=depends or [])


def test_known_codes_and_multi_label_rows_follow_the_taxonomy() -> None:
    issues = [_issue("typo", "SEMANTIC_STATUS_TYPO"), _issue("time", "FORMAT_AMBIGUOUS_DATE")]
    tasks, routes = Router().route(issues, "s")
    assert {(task.worker_id, tuple(task.issue_ids)) for task in tasks} == {("W4", ("typo",)), ("W2", ("time",))}
    assert {route.reason for route in routes} == {"taxonomy"}
    assert Router().route(issues, "s", admissible={"time": ["W7"]})[1][0].destination == "REVIEW"
    with pytest.raises(ValueError, match="unique IDs"):
        Router().route([issues[0], issues[0]], "s")
    with pytest.raises(ValueError, match="unsupported worker"):
        Router().route(issues, "s", admissible={"time": ["W9"]})


def test_learned_router_does_not_promote_an_excluded_low_probability_worker() -> None:
    class Scores:
        labels = ("W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "REVIEW")
        threshold = 0.30

        def probabilities(self, issues):
            return np.array([[0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.66, 0.06, 0.04]])

    router = Router(model=Scores())
    unknown = _issue("a", "UNCLASSIFIED")
    assert router.route([unknown], "s")[1][0].destination == "REVIEW"
    assert router.route([unknown], "s", admissible={"a": ["W2"]})[1][0].destination == "REVIEW"
    assert router.route([unknown], "s", admissible={"a": ["W7", "W2"]})[1][0].destination == "W7"
    exact = _issue("exact", "FORMAT_CURRENCY_TEXT")
    assert router.route([exact], "s")[0][0].worker_id == "W2"


def test_router_json_round_trip(tmp_path) -> None:
    model, report = train()
    target = tmp_path / "router.json"
    payload = {**asdict(model), "vocabulary": {term: int(index) for term, index in model.vocabulary.items()}}
    write_document(target, {"version": 1, "context": CONTEXT, **payload})
    result = RouterModel.load(target, Settings.load())
    issue = _issue("a", "UNCLASSIFIED")
    np.testing.assert_allclose(result.probabilities([issue]), model.probabilities([issue]))
    assert report["fit_cases"] == 45


def test_pos_benchmark_rejects_lower_review_rate_with_unsafe_dispatches() -> None:
    class Scores:
        labels = ("W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "REVIEW")
        threshold = .30

        def probabilities(self, issues):
            return np.tile([.04, .68, .04, .04, .04, .04, .04, .04, .04], (len(issues), 1))

    cases = [
        _case("valid", "date", "W2", "time", "orders", "placed_at", "Slash date", "source_backed"),
        _case("unsafe", "price", "REVIEW", "money", "orders", "gross_amount", "Unexplained total", "challenge"),
        _case("known", "status", "W4", "", "orders", "status", "", "known_controls",
              code="SEMANTIC_STATUS_TYPO"),
    ]
    report = evaluate(Scores(), cases, Settings.load())
    learned = report["metrics"]["constrained_logistic"]["ambiguous_total"]
    assert (learned["reviews"], learned["wrong_worker_assignments"], learned["required_reviews_missed"]) == (0, 1, 1)
    assert report["known_code_parity"]
    assert not report["enablement_gate_passed"]


def test_dag_correctness_including_skipped_stages_and_bad_edges() -> None:
    tasks = [_task(worker) for worker in ("W7", "W6", "W3", "W2", "W8", "W5", "W1", "W4")]
    actual = schedule(tasks)
    assert [task.worker_id for task in actual] == ["W1", "W2", "W4", "W5", "W6", "W8", "W3", "W7"]
    assert next(task for task in actual if task.worker_id == "W8").depends_on == ["W5", "W6"]
    assert schedule([_task("W7"), _task("W2")])[1].depends_on == ["W2"]
    with pytest.raises(ValueError, match="contradicts"):
        schedule([_task("W1", depends=["W4"]), _task("W4")])
    with pytest.raises(ValueError, match="Self or missing"):
        schedule([_task("W2", depends=["bad"])])
    with pytest.raises(ValueError, match="cycle"):
        schedule([_task("W1", suffix="a", depends=["W1b"]), _task("W1", suffix="b", depends=["W1a"])])
