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
