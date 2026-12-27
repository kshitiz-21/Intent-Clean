"""Check W6 feature isolation, disjoint grouping and independent safety."""

from collections import Counter

import pytest

from src.profile import Settings
from src.workers.base import Record, SourcePolicy, decision
from src.workers.w6_outlet import OutletWorker
from training.benchmark_w6_fodors import fit, metrics
from training.fodors_zagat import Listing, Pair, blocked, features, partition_pairs, split_records


def _listing(name, address="10 Main Street", city="Boston", phone="617-555-0103"):
    return Listing(name, address, city, phone, "Cafe")


def test_class_label_and_all_identifiers_stay_outside_feature_vector():
    attributes = {"name": "Café Example", "addr": "10 Main Street", "city": "Boston",
                  "phone": "617-555-0103", "type": "Cafe"}
    raw = {**attributes, "subject_id": "0001", "class": "1", "outlet_id": "1", "matching": "True"}
    changed = {**attributes, "subject_id": "83", "class": "0", "outlet_id": "2", "matching": "False"}
    other = _listing("Cafe Example")
    assert features(Listing.from_row(raw), other) == features(Listing.from_row(changed), other)
    vector = features(Listing.from_row(raw), other)
    assert vector[:4] == (0., 0., 0., 0.)
    assert vector[5:] == (1., 0., 1.)
    assert 0 < vector[4] < 1


def test_positive_and_name_components_are_outlet_disjoint_and_seeded():
    records = {(i % 2, str(i)): _listing(f"Location {i}") for i in range(44)}
    records[0, "0"] = _listing("Café Central")
    records[1, "3"] = _listing("CAFE-CENTRAL")
    pairs = [Pair((0, "0"), (1, "1"), True), Pair((0, "2"), (1, "3"), False)]
    assignment = split_records(records, pairs, 73)
    assert assignment == split_records(dict(reversed(list(records.items()))), pairs[::-1], 73)
    assert assignment[0, "0"] == assignment[1, "1"] == assignment[1, "3"]
    assert set(Counter(part for part, group in set(assignment.values()))) == {"train", "validation", "test"}
    retained = partition_pairs(pairs, assignment)
    endpoint_sets = {}
    for part, rows in retained.items():
        endpoint_sets[part] = {key for pair in rows for key in (pair.left, pair.right)}
        assert all(assignment[key][0] == part for key in endpoint_sets[part])
    assert not endpoint_sets["train"] & endpoint_sets["validation"]
    assert not endpoint_sets["train"] & endpoint_sets["test"]
    assert not endpoint_sets["validation"] & endpoint_sets["test"]


def test_blocked_labels_use_only_supplied_positives():
    a, b, c = (0, "a"), (1, "b"), (1, "c")
    records = {a: _listing("Hearth Cafe"), b: _listing("Hearth Café"), c: _listing("Blue Cafe")}
    assert blocked(records, [Pair(a, b, True)]) == [Pair(a, b, True), Pair(a, c, False)]


def test_logistic_fit_is_deterministic_and_never_consumes_identity_slots():
    a = features(_listing("Hearth Cafe"), _listing("Hearth Café"))
    b = features(_listing("Hearth Cafe"), _listing("Bravos", "49 King Street", "Chicago"))
    sample = [([a, b, b, a], [True, False, False, True])]
    first, second = fit(sample, 19), fit(sample, 19)
    altered = (1., 1., 1., 1., a[4], a[5], 1., a[7])
    assert first.scores([a, altered, b]) == pytest.approx(second.scores([a, a, b]))


def test_identical_text_and_perfect_score_cannot_merge_distinct_branches():
    worker = OutletWorker(Settings.load())
    policy = SourcePolicy(outlet_namespace="verified")
    values = {"outlet_id": "A1", "brand_id": "brand", "venue_id": "venue",
              "outlet_name": "Hearth Cafe", "address": "10 Main Street"}
    first = Record("row1", "outlets", "a", values)
    for change in ({"outlet_id": "A2"}, {"brand_id": "other"}, {"venue_id": "other"}, {"outlet_id": ""}):
        second = Record("row2", "outlets", "b", {**values, **change})
        case = worker.case(first, "outlet_link", policy, peers=((second, policy),))
        assert decision(case, worker.kind, [1.0], .95)[0] is None


def test_wilson_interval_is_undefined_when_model_abstains():
    assert metrics([False, False], [True, False])["precision_wilson_95"] is None
    perfect = metrics([True, True], [True, True])
    assert perfect["precision_wilson_95"] == pytest.approx([.342380, 1.0])
