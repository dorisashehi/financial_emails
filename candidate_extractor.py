
import re
import pycountry

from decimal import Decimal
from datetime import date
from dataclasses import dataclass, asdict


# ISO currency codes
ISO_CURRENCIES = {
    currency.alpha_3
    for currency in pycountry.currencies
}


# Supported currency symbols
CURRENCY_SYMBOLS = "$€£¥"


# Common financial number formats
NUMBER_PATTERN = (
    r"(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d+)?"
)


# Currency followed by an amount, or amount followed by currency
AMOUNT_PATTERN = re.compile(
    rf"(?<!\w)"
    rf"(?P<currency1>[A-Z]{{3}}|[$€£¥])"
    rf"\s*"
    rf"(?P<amount1>{NUMBER_PATTERN})"
    rf"(?!\w|[.,]\d)"
    rf"|"
    rf"(?<![\w.,])"
    rf"(?P<amount2>{NUMBER_PATTERN})"
    rf"\s*"
    rf"(?P<currency2>[A-Z]{{3}}|[$€£¥])"
    rf"(?!\w)"
)


MONTH_PATTERN = (
    r"January|February|March|April|May|June|"
    r"July|August|September|October|November|December"
)


DATE_PATTERN = re.compile(
    rf"\b(?:"
    rf"\d{{4}}-\d{{2}}-\d{{2}}"
    rf"|\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{4}}"
    rf"|\d{{1,2}}\s+(?:{MONTH_PATTERN})\s+\d{{4}}"
    rf"|(?:{MONTH_PATTERN})\s+\d{{1,2}},?\s+\d{{4}}"
    rf")\b",
    re.IGNORECASE
)


REFERENCE_PATTERN = re.compile(
    r"\b(?:"
    r"quote\s+reference"
    r"|reference(?:\s+(?:no\.?|number|id))?"
    r"|notice\s+id"
    r"|invoice(?:\s+(?:no\.?|number|id))?"
    r")"
    r"\s*[:#]?\s*"
    r"([A-Z0-9][A-Z0-9/-]*)\b",
    re.IGNORECASE
)


PAYMENT_TERMS_PATTERN = re.compile(
    r"\b(\d+)\s+(?:calendar\s+)?days?\s+"
    r"(?:from|after)\b",
    re.IGNORECASE
)


@dataclass
class AmountCandidate:
    raw_text: str
    amount: str
    currency: str | None
    context: str


@dataclass
class ExtractionCandidates:
    amounts: list[AmountCandidate]
    currencies: list[str]
    currency_symbols: list[str]
    dates: list[str]
    ambiguous_dates: list[str]
    references: list[str]
    payment_terms_days: list[int]

    def to_dict(self) -> dict:
        return asdict(self)


def get_context(
    text: str,
    start: int,
    end: int,
    window: int = 80
) -> str:
    """Return surrounding text for a candidate."""

    return text[
        max(0, start - window):
        min(len(text), end + window)
    ].strip()


def extract_amounts(text: str) -> list[AmountCandidate]:
    """Identify potential currency-linked financial amounts."""

    candidates = []

    for match in AMOUNT_PATTERN.finditer(text):

        raw_amount = (
            match.group("amount1")
            or match.group("amount2")
        )

        raw_currency = (
            match.group("currency1")
            or match.group("currency2")
        )

        if (
            raw_currency not in ISO_CURRENCIES
            and raw_currency not in CURRENCY_SYMBOLS
        ):
            continue

        amount = Decimal(raw_amount.replace(",", ""))

        # Currency symbols alone do not establish an ISO code.
        currency = (
            raw_currency
            if raw_currency in ISO_CURRENCIES
            else None
        )

        candidates.append(
            AmountCandidate(
                raw_text=match.group(0),
                amount=str(amount),
                currency=currency,
                context=get_context(
                    text,
                    match.start(),
                    match.end()
                )
            )
        )

    return candidates


def extract_currencies(text: str) -> list[str]:
    """Identify potential ISO currency codes."""

    tokens = re.findall(r"\b[A-Z]{3}\b", text)

    return sorted({
        token for token in tokens
        if token in ISO_CURRENCIES
    })


def extract_dates(text: str) -> list[str]:
    """Identify supported date expressions."""

    return list(dict.fromkeys(
        match.group(0)
        for match in DATE_PATTERN.finditer(text)
    ))


def is_ambiguous_date(value: str) -> bool:
    """Check whether a date has two valid interpretations."""

    match = re.fullmatch(
        r"(\d{1,2})([/-])(\d{1,2})\2(\d{4})",
        value
    )

    if not match:
        return False

    first = int(match.group(1))
    second = int(match.group(3))
    year = int(match.group(4))

    if first == second:
        return False

    try:
        # Month/day/year interpretation
        date(year, first, second)

        # Day/month/year interpretation
        date(year, second, first)

        return True

    except ValueError:
        return False


def extract_references(text: str) -> list[str]:
    """Identify potential document references."""

    references = REFERENCE_PATTERN.findall(text)

    # Filter out ordinary words matched by the pattern.
    return list(dict.fromkeys(
        reference for reference in references
        if any(character.isdigit() for character in reference)
    ))


def extract_payment_terms(text: str) -> list[int]:
    """Identify payment terms expressed as a number of days."""

    return sorted({
        int(value)
        for value in PAYMENT_TERMS_PATTERN.findall(text)
    })


def extract_candidates(text: str) -> ExtractionCandidates:
    """Run all traditional candidate extraction methods."""

    dates = extract_dates(text)

    return ExtractionCandidates(
        amounts=extract_amounts(text),

        currencies=extract_currencies(text),

        currency_symbols=sorted({
            symbol for symbol in CURRENCY_SYMBOLS
            if symbol in text
        }),

        dates=dates,

        ambiguous_dates=[
            value for value in dates
            if is_ambiguous_date(value)
        ],

        references=extract_references(text),

        payment_terms_days=extract_payment_terms(text)
    )
