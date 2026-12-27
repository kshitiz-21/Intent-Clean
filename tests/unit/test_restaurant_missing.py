"""Exercise masking isolation and exact arithmetic on synthetic examples."""

import pytest

from training.restaurant_missing import (assigned_orders, baseline_predictions, baselines, exact_arithmetic,
                                         make_case, measure)


@pytest.fixture
def row():
    return {"Order ID": "001", "Customer ID": "909", "Category": "Drinks", "Item": "Tea",
            "Price": "2.50", "Quantity": "4", "Order Total": "10", "Order Date": "2024-01-01",
            "Payment Method": "Cash"}


def test_order_groups_remain_whole_and_seeded(row):
    rows = [{**row, "Order ID": str(n)} for n in range(10)] + [row]
    allocation = assigned_orders(rows, 9)
    assert allocation == assigned_orders(rows[::-1], 9)
    assert len(allocation) == len({item["Order ID"] for item in rows})
    assert all(allocation[item["Order ID"]] in {"train", "validation", "test"} for item in rows)


def test_price_learned_features_cannot_see_target_or_total(row):
    case = make_case(row, ("Price",), "Price")
    edited = {**row, "Price": "8", "Order Total": "32", "Order ID": "other", "Customer ID": "different"}
    again = make_case(edited, ("Price",), "Price")
    assert case.features == again.features
    assert case.truth != again.truth
    assert "Price" not in case.visible
    assert exact_arithmetic(case, "Price") == 2.5
    assert exact_arithmetic(again, "Price") == 8


def test_item_features_exclude_taxonomy_price_and_amount(row):
    masked = make_case(row, ("Item",), "Item")
    alternative = {**row, "Item": "Cake", "Category": "Desserts", "Price": "8", "Order Total": "32"}
    other = make_case(alternative, ("Item",), "Item")
    assert masked.features == other.features
    assert masked.truth != other.truth


def test_baselines_abstain_and_quantity_requires_integer(row):
    present = make_case(row, ("Price",), "Price")
    rules = baselines([present], "Price")
    double = make_case(row, ("Item", "Price"), "Price")
    assert baseline_predictions([present, double], "Price", rules)["item_price_lookup"] == [2.5, None]
    assert exact_arithmetic(double, "Price") == 2.5
    bad = make_case({**row, "Order Total": "11"}, ("Quantity",), "Quantity")
    assert exact_arithmetic(bad, "Quantity") is None
    all_missing = make_case(row, ("Item", "Price", "Quantity", "Order Total"), "Quantity")
    assert exact_arithmetic(all_missing, "Quantity") is None
    assert measure([all_missing], [None], "Quantity") == {
        "mae": None, "support": 1, "predictions": 0, "abstentions": 1, "coverage": 0.0,
    }


def test_natural_absence_cannot_become_gold_or_required_features(row):
    assert make_case({**row, "Price": ""}, ("Price",), "Price") is None
    assert make_case({**row, "Quantity": ""}, ("Price",), "Price") is None
    assert make_case({**row, "Payment Method": ""}, ("Item",), "Item") is None
