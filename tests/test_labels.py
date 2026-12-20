"""Tests for the answer-labelling rules in collect.py. Run with:  python -m pytest tests"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from collect import is_correct, normalize  # noqa: E402


@pytest.mark.parametrize("pred, golds, question, expected", [
    # Turkish suffixes and casing
    ("Ankara'dır", ["Ankara"], "", True),
    ("İstanbul", ["Istanbul"], "", True),
    ("ANKARA", ["Ankara"], "", True),
    # whole words only
    ("Nigeria", ["Niger"], "", False),
    # only the first line counts
    ("Paris\nLyon", ["Lyon"], "", False),
    # a gold answer that appears in the question proves nothing
    ("Luxembourg", ["Luxembourg"], "What is the capital of Luxembourg?", False),
    # continent spellings the models produce
    ("Europa", ["Europe", "Avrupa"], "", True),
    ("Afrik'de", ["Africa", "Afrika"], "", True),
    ("Oceaniya", ["Oceania", "Okyanusya"], "", True),
    # calling codes
    ("+90", ["+90"], "", True),
    ("90", ["+90"], "", True),
    ("0090", ["+90"], "", True),
    ("00 90", ["+90"], "", True),
    ("011 90", ["+90"], "", True),
    ("+20", ["+90"], "", False),
    ("1-800-325-7664", ["+1"], "", False),
    # Unicode digits
    ("22６", ["+226"], "", True),
    ("29₁", ["+291"], "", True),
])
def test_is_correct(pred, golds, question, expected):
    assert is_correct(pred, golds, question) == expected


def test_normalize_turkish():
    assert normalize("Ankara'dır") == "ankara dir"
    assert normalize("IĞDIR") == "igdir"
    assert normalize("Moskova’da") == "moskova da"
