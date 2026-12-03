from unittest.mock import Mock

import numpy as np

from audio_io import QwenTTSEngine, WordStreamBuffer


def test_kyutai_spells_complete_ids_and_amounts_across_text_deltas():
    buf = WordStreamBuffer()
    assert buf.push("Your order NW") == ["Your", "order"]
    assert buf.push("48") == []
    assert buf.push("21 cost $68.") == ["N", "W", "four", "eight", "two", "one", "cost"]
    assert buf.push("50, with 15% off.") == ["sixty", "eight", "dollars", "fifty", "cents,", "with", "fifteen", "percent", "off."]
    assert buf.flush() == []
    assert buf.push("Order ID 0031") == ["Order", "ID"]
    assert buf.flush() == ["zero", "zero", "three", "one"]


def test_qwen_model_receives_spoken_form_of_call_text():
    engine = QwenTTSEngine(speed=1.0)
    engine._model = Mock()
    engine._model.stream_words.return_value = ((np.ones(240), "Order") for _ in range(1))
    list(engine.stream_chunks("Order NW4821 cost $68.00."))
    first, words, _, voice = engine._model.stream_words.call_args.args
    assert voice == "Aiden"
    assert [first, *iter(words.get_nowait, None)] == "Order N W four eight two one cost sixty eight dollars.".split()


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
