"""Text normalisation, tokenisation and business-concept extraction.

The concept lexicon lets the offline (no API key) embedder and reranker
capture cross-vocabulary relevance such as "Diwali offer" <-> "UPI cashback",
which plain keyword matching misses.
"""

import re
import unicodedata

_ZERO_WIDTH = re.compile(r"[​-‏ - ⁠-⁯﻿]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TOKEN = re.compile(r"[a-z0-9₹]+(?:-[a-z0-9]+)*")

STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or our the this to we will with"
    " all any during above below over per via into their them they you your us".split()
)

CONCEPTS: dict[str, frozenset[str]] = {
    "festive": frozenset(
        "diwali deepavali festival festive festivals holi navratri dussehra eid christmas onam pongal"
        " season seasonal new-year".split()
    ),
    "promotion": frozenset(
        "offer offers discount discounts cashback promo promotion promotions deal deals coupon coupons"
        " sale sales off reward rewards loyalty voucher vouchers".split()
    ),
    "payments": frozenset(
        "upi payment payments pay paying wallet wallets card cards checkout fintech transaction"
        " transactions gateway pos".split()
    ),
    "food_delivery": frozenset(
        "food delivery deliveries restaurant restaurants meal meals dining swiggy zomato grocery"
        " groceries quick-commerce".split()
    ),
    "ecommerce": frozenset(
        "ecommerce e-commerce shopping marketplace retail merchant merchants seller sellers flipkart"
        " amazon online-shopping".split()
    ),
    "banking": frozenset(
        "bank banking loan loans emi credit debit account accounts deposit finance financing lending"
        " co-branded".split()
    ),
    "automotive": frozenset(
        "auto automotive bike bikes motorcycle motorcycles vehicle vehicles scooter scooters"
        " two-wheeler two-wheelers car cars ev dealership dealerships".split()
    ),
    "logistics": frozenset(
        "logistics shipping courier warehouse warehousing fleet last-mile freight supply-chain".split()
    ),
    "travel": frozenset("travel flight flights hotel hotels booking bookings trip trips holiday tourism".split()),
    "insurance": frozenset("insurance insure policy policies premium cover coverage claim claims".split()),
}

_WORD_TO_CONCEPTS: dict[str, set[str]] = {}
for _concept, _words in CONCEPTS.items():
    for _word in _words:
        _WORD_TO_CONCEPTS.setdefault(_word, set()).add(_concept)


def sanitize(text: str) -> str:
    """Normalise unicode and strip invisible / control characters used to smuggle payloads."""
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH.sub("", text)
    text = _CONTROL.sub("", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(sanitize(text).lower()) if t not in STOPWORDS]


def concepts(text: str) -> set[str]:
    found: set[str] = set()
    for token in tokenize(text):
        found |= _WORD_TO_CONCEPTS.get(token, set())
        # Hyphenated forms such as "two-wheeler" also count by their parts.
        if "-" in token:
            for part in token.split("-"):
                found |= _WORD_TO_CONCEPTS.get(part, set())
    return found
