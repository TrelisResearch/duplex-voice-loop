"""Written-to-spoken forms for completed TTS words. Keep tool and transcript text verbatim."""

import re

from zyphra_textnorm import normalize

_NUMBER_OR_SYMBOL = re.compile(r"[\d$€£¥%°½¼¾⅓⅔]")
_CODE = re.compile(r"""(["'“(]*)([A-Za-z]{1,6}-?)?([0-9]{2,})([.,!?;:"'”)]*)""")
_ID_LABELS = {"id", "code", "number", "numéro"}
_DIGITS = {
    "en": "zero one two three four five six seven eight nine".split(),
    "fr": "zéro un deux trois quatre cinq six sept huit neuf".split(),
}
_VOWEL_GROUPS = re.compile(r"[aeiouyàâäéèêëîïôöùûü]+")
_NON_ALNUM = re.compile(r"[^a-zA-ZÀ-ÿ0-9]")


def spoken_word(word: str, previous: str = "", language: str = "en") -> str:
    if not _NUMBER_OR_SYMBOL.search(word):
        return word
    code = _CODE.fullmatch(word)
    if code:
        opening, prefix, digits, closing = code.groups()
        label = previous.lower().rstrip(":")
        # "order 24 lamps" is a quantity. A prefix or a long number indicates an order reference.
        order_reference = label in {"order", "commande"} and (prefix or len(digits) >= 4)
        if label in _ID_LABELS or order_reference or (prefix and prefix.isupper()) or (not prefix and digits.startswith("0")):
            letters = (prefix or "").rstrip("-").upper()
            parts = [*letters, *(_DIGITS[language][int(d)] for d in digits)]
            return opening + " ".join(parts) + closing
    return normalize(word, language)


def estimate_word_duration_s(word: str, *, speed: float = 1.0) -> float:
    """Estimate spoken playback duration in seconds for one normalized spoken word."""
    cleaned = word.strip()
    if not cleaned:
        return 0.0
    letters = _NON_ALNUM.sub("", cleaned).lower()
    if not letters:
        return 0.0
    if letters == "w":
        syllables = 3
    elif len(letters) == 1:
        syllables = 1
    elif letters.isdigit():
        syllables = len(letters)
    else:
        syllables = len(_VOWEL_GROUPS.findall(letters))
        if letters.endswith("e") and not letters.endswith("le") and syllables > 1:
            syllables -= 1
        syllables = max(1, syllables)
    base_s = 0.09 + 0.145 * syllables
    tail = cleaned.rstrip("\"'”’)")
    if tail.endswith((".", "!", "?")):
        base_s += 0.18
    elif tail.endswith((",", ";", ":")):
        base_s += 0.10
    return base_s / max(0.5, float(speed))


def estimate_spoken_duration_s(text: str, *, speed: float = 1.0, language: str = "en") -> float:
    """Estimate spoken duration for raw text by normalizing IDs/numbers into spoken words first."""
    prev = ""
    total = 0.0
    for raw in text.split():
        expanded = spoken_word(raw, prev, language)
        prev = raw
        for w in expanded.split():
            total += estimate_word_duration_s(w, speed=speed)
    return total
