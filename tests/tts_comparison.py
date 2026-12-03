"""Replay identical word arrivals to both warm engines on a real Mac speaker."""

from pathlib import Path

import pytest
from kyutai_device_smoke import check_playback


@pytest.mark.parametrize("backend", ["kyutai", "qwen"])
@pytest.mark.parametrize("cadence", ["steady", "recorded"])
def test_same_words_same_speaker(backend, cadence):
    schedule = None
    if cadence == "recorded":
        # Completed-word arrival times from the recorded lamp reply. The three
        # spoken words in "$68," became available together after its trailing space.
        schedule = [
            (0, "It's"), (0.164, "for"), (0.400, "a"), (0.727, "Ceramic"),
            (0.961, "Table"), (1.047, "Lamp"), (1.132, "that"), (1.360, "cost"),
            (1.872, "sixty"), (1.872, "eight"), (1.872, "dollars,"), (2.055, "and"),
            (2.195, "it"), (2.335, "was"), (2.561, "delivered"), (2.644, "yesterday."),
        ]
    check_playback(backend, Path("tmp/tts-comparison") / f"{backend}-{cadence}.wav", schedule)
