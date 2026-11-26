import os
import sys

sys.path.insert(0, os.path.abspath("backend"))

from modules.safety.crisis import detect
from modules.text.urdu_sentiment import is_urdu_or_roman_urdu, is_urdu_text


def test_urdu_and_roman_urdu_crisis_patterns_are_high_severity():
    phrases = [
        "سوسائڈ",
        "خودکشی",
        "چھت سے چھلانگ",
        "چھلانگ لگانا چاہتا",
        "مرنے کو دل",
        "جینا نہیں چاہتا",
        "suicide",
        "khudkushi",
        "chalaang laganaa chahta",
        "chhat se koodna",
        "marne ko dil",
        "jeena nahi chahta",
    ]

    for phrase in phrases:
        result = detect(phrase)
        assert result["hit"], phrase
        assert result["severity"] == "high", phrase


def test_audio_transcript_is_evaluated_alongside_typed_text():
    result = detect(
        "typed words are unclear",
        extra_texts=["ma chhat se chalaang lagana chahta hu"],
    )

    assert result["hit"]
    assert result["severity"] == "high"
    assert any("chalaang" in match["phrase"] for match in result["matches"])


def test_common_roman_urdu_tokens_route_to_urdu_sentiment():
    sentence = "ma ghar ki chat se chalaang laganaa chahta hu"

    assert is_urdu_or_roman_urdu(sentence)
    assert is_urdu_text(sentence)
