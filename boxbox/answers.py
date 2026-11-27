"""Reading boxes out of model text."""

import re

NUMBER = r"(-?\d+(?:\.\d+)?)"
FOUR_NUMBERS = re.compile(r"\[\s*" + r"\s*,\s*".join([NUMBER] * 4) + r"\s*\]")


def parse_boxes(text):
    """All [a, b, c, d] lists of four numbers in the text, in order of appearance."""
    return [[float(v) for v in match] for match in FOUR_NUMBERS.findall(text or "")]
