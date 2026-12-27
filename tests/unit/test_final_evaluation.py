"""Verify scoring distinctions needed by the final holdout report."""

from src.integrate import CandidateSnapshot
from src.workers.base import Record
from training.final_evaluation import components, parent_counts, value_equal


def test_final_scoring_keeps_ambiguous_dates_distinct_and_compares_money_exactly():
    assert value_equal("gross_amount", "600.00", "600")
    assert not value_equal("gross_amount", "INR 600", "600")
    assert not value_equal("placed_at", "03/04/2026", "2026-04-03")
    assert value_equal("placed_at", "2026-04-03 12:00:00+0530", "2026-04-03T12:00:00+05:30")


def test_duplicate_gold_components_do_not_merge_negative_pairs():
    pairs = [{"row_ids": ["A", "B"], "duplicate": True}, {"row_ids": ["B", "C"], "duplicate": True},
             {"row_ids": ["A", "D"], "duplicate": False}]
    assert components(pairs, "duplicate") == {"A": "A", "B": "A", "C": "A"}


def test_foreign_key_diagnostic_distinguishes_absent_and_ambiguous_parents():
    rows = {key: Record(key, table, "source", {"order_key": order}, 2)
            for key, table, order in (("o1", "orders", "K"), ("o2", "orders", "K"),
                                      ("i1", "order_items", "K"), ("i2", "order_items", "missing"))}
    assert parent_counts(CandidateSnapshot(rows), ["i1", "i2"]) == {0: 1, 2: 1}
    assert parent_counts(CandidateSnapshot(rows, {"o2": {"duplicate_of": "o1"}}), ["i1", "i2"]) == {0: 1, 1: 1}
