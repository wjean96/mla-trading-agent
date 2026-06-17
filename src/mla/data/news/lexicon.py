"""Keyword lexicon for classifying macro / geopolitical news by title.

Each category maps to a list of keywords. Keywords are matched with word boundaries to
avoid substring false positives such as ``"software"`` matching ``war`` or
``"Covidien"`` matching ``covid``.
"""

import re
from typing import List, Tuple

MACRO_LEXICON = {
    "war": [
        "war", "invasion", "invade", "military", "missile", "airstrike",
        "troops", "conflict", "ceasefire", "sanction", "ukraine", "russia",
        "israel", "hamas", "gaza", "iran", "north korea", "taiwan strait",
        "geopolitical", "nato",
    ],
    "pandemic": [
        "pandemic", "covid", "coronavirus", "covid-19", "outbreak",
        "lockdown", "quarantine", "epidemic", "virus outbreak", "omicron",
    ],
    "monetary": [
        "rate hike", "rate cut", "interest rate", "federal reserve", "the fed",
        "fomc", "powell", "tapering", "quantitative easing", "monetary policy",
        "treasury yield", "yield curve",
    ],
    "inflation": [
        "inflation", "cpi", "consumer price", "deflation", "stagflation",
        "price surge", "cost of living",
    ],
    "financial_crisis": [
        "recession", "market crash", "financial crisis", "banking crisis",
        "bank collapse", "bankruptcy", "default", "debt ceiling", "credit crunch",
        "bear market", "selloff", "sell-off", "meltdown", "contagion",
        "svb", "silicon valley bank", "lehman", "bailout",
    ],
    "trade": [
        "tariff", "trade war", "trade deal", "export ban", "sanctions",
        "supply chain", "embargo", "opec",
    ],
}

# Flattened (category, keyword, compiled_regex) triples with case-insensitive,
# word-boundary patterns.
_FLAT: List[Tuple[str, str, "re.Pattern"]] = [
    (cat, kw, re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE))
    for cat, kws in MACRO_LEXICON.items()
    for kw in kws
]


def match_macro(title: str) -> List[Tuple[str, str]]:
    """Finds macro keywords in a news title.

    Args:
        title: The article title to scan (case-insensitive).

    Returns:
        A list of ``(category, keyword)`` pairs for every keyword found. Empty if none
        match.
    """
    return [(cat, kw) for cat, kw, rgx in _FLAT if rgx.search(title)]
