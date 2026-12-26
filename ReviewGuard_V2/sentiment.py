"""Simple lexicon-based sentiment score for a review text.
Returns a number from -1 (very negative) to +1 (very positive), 0 if no opinion words are found.

How it works: count positive and negative opinion words. A word like "not" just before an
opinion word flips it ("not happy" is negative). Score = (positive - negative) / (positive + negative).
This is a small, easy-to-explain method. A bigger tool (VADER) or a BERT model can replace it later.
"""
import re

POSITIVE = {"good", "great", "nice", "decent", "happy", "love", "loved", "like", "amazing", "perfect",
            "best", "excellent", "recommended", "worth", "super", "easy", "fine", "comfortable",
            "helpful", "awesome", "wonderful", "satisfied", "well"}
NEGATIVE = {"poor", "bad", "worse", "worst", "terrible", "broke", "broken", "stopped", "noisy",
            "damaged", "unclear", "late", "slow", "average", "nothing", "disappointed", "waste",
            "off", "long", "issue", "problem", "defective", "cheap"}
NEGATORS = {"not", "no", "never", "without", "hardly"}


def sentiment_score(text):
    tokens = re.findall(r"[a-z']+", str(text).lower())
    pos = neg = 0
    for i, word in enumerate(tokens):
        polarity = 1 if word in POSITIVE else -1 if word in NEGATIVE else 0
        if polarity == 0:
            continue
        before = tokens[max(0, i - 3):i]
        if any(t in NEGATORS or t.endswith("n't") for t in before):
            polarity = -polarity
        if polarity > 0:
            pos += 1
        else:
            neg += 1
    if pos + neg == 0:
        return 0.0
    return round((pos - neg) / (pos + neg), 3)
