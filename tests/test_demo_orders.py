import pytest

from tools import build_default_tools


@pytest.mark.parametrize(
    "arguments",
    [
        {"order_id": "30105"},
        {"order_id": "NW48210"},
        {"order_id": ""},
        {},
    ],
)
def test_unknown_or_missing_order_cannot_return_another_item(arguments):
    result = build_default_tools().execute("lookup_order", arguments)
    assert "error" in result
    assert "item" not in result
    assert "eligible_for_refund_or_replacement" not in result


@pytest.mark.parametrize(
    ("spoken_id", "order_id", "item"),
    [
        ("n w 4 8 2 1", "NW4821", "Ceramic Table Lamp"),
        ("33 105", "33105", "Linen Throw Blanket"),
    ],
)
def test_sample_order_ids_round_trip(spoken_id, order_id, item):
    result = build_default_tools().execute("lookup_order", {"order_id": spoken_id})
    assert result["order_id"] == order_id
    assert result["item"] == item
