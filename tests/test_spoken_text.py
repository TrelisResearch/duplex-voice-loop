import pytest

from audio_io import WordStreamBuffer
from spoken_text import estimate_spoken_duration_s, estimate_word_duration_s


def test_kyutai_spells_complete_ids_and_amounts_across_text_deltas():
    buf = WordStreamBuffer()
    assert buf.push("Your order NW") == ["Your", "order"]
    assert buf.push("48") == []
    assert buf.push("21 cost $68.") == ["N", "W", "four", "eight", "two", "one", "cost"]
    assert buf.push("50, with 15% off.") == [
        "sixty",
        "eight",
        "dollars",
        "fifty",
        "cents,",
        "with",
        "fifteen",
        "percent",
        "off.",
    ]
    assert buf.flush() == []
    assert buf.push("Order ID 0031") == ["Order", "ID"]
    assert buf.flush() == ["zero", "zero", "three", "one"]


def test_spoken_quantities_and_identifiers_have_distinct_readings():
    def spoken_clause(text):
        buf = WordStreamBuffer()
        return " ".join(buf.push(text) + buf.flush())

    assert spoken_clause("Please order 24 lamps.") == "Please order twenty four lamps."
    assert spoken_clause("Order NW-4821 has 12 lamps.") == "Order N W four eight two one has twelve lamps."
    assert spoken_clause("Enter code 24.") == "Enter code two four."
    assert spoken_clause("Is it on its way?") == "Is it on its way?"


def test_french_stream_spellout_preserves_leading_zero():
    buf = WordStreamBuffer(language="fr")
    assert buf.push("Votre commande 0102 ") == ["Votre", "commande", "zéro", "un", "zéro", "deux"]


def test_estimated_spoken_duration_weights_codes_and_amounts_above_short_words():
    yes_s = estimate_spoken_duration_s("yes", speed=1.0)
    code_s = estimate_spoken_duration_s("NW4821", speed=1.0)
    price_s = estimate_spoken_duration_s("$68.50", speed=1.0)
    assert 0.15 <= yes_s <= 0.30
    assert code_s > yes_s * 5.0
    assert price_s > yes_s * 5.0
    assert estimate_word_duration_s("yes.", speed=1.0) > estimate_word_duration_s("yes", speed=1.0)
    assert estimate_spoken_duration_s("NW4821", speed=1.15) == pytest.approx(code_s / 1.15, rel=1e-4)

    buf = WordStreamBuffer()
    buf.push("Order NW4821")
    assert buf.pending_duration_s(speed=1.0) == pytest.approx(code_s, rel=1e-4)
