"""Tests for the sentiment function.  Run: python -m pytest -v"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sentiment import sentiment_score  # noqa: E402


def test_positive_text_is_positive():
    assert sentiment_score("Happy with the shoes, works as described") > 0


def test_negative_text_is_negative():
    assert sentiment_score("Poor finish on the bag, stopped working") < 0


def test_not_flips_the_meaning():
    assert sentiment_score("Not happy with the mixer") < 0


def test_text_without_opinion_words_is_zero():
    assert sentiment_score("The parcel came in a box") == 0
    assert sentiment_score("") == 0


def test_score_stays_between_minus_one_and_one():
    for text in ("great great great", "bad bad bad", "good but bad"):
        assert -1 <= sentiment_score(text) <= 1
