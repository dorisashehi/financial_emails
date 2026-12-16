
import re

from decimal import Decimal
from datetime import date, datetime, timedelta
from dataclasses import dataclass

from preprocessor import clean_text

from candidate_extractor import (
    ExtractionCandidates,
    extract_amounts,
    extract_dates,
    extract_payment_terms,
    is_ambiguous_date
)

from schemas import LLMExtraction, ISO_CURRENCIES


@dataclass
class VerificationResult:
    """Verified values and detected problems."""

    document_type: str
    counterparty: str | None
    amount: float | None
    currency: str | None
    due_date: str | None
    reference: str | None
    issues: list[str]


def normalize_evidence(
    evidence: str | None
) -> str | None:
    """Normalize whitespace and enclosing quotation marks."""

    if not evidence:
        return None

    evidence = clean_text(evidence).strip()

    if (
        len(evidence) >= 2
        and evidence[0] == evidence[-1]
        and evidence[0] in ('"', "'")
    ):
        evidence = evidence[1:-1].strip()

    return evidence or None


def evidence_exists(
    evidence: str | None,
    original_text: str
) -> bool:
    """Check whether evidence appears in the source."""

    normalized = normalize_evidence(evidence)

    if normalized is None:
        return False

    return normalized in clean_text(original_text)


def contains_value(
    value: str,
    evidence: str
) -> bool:
    """Check for a value without accepting partial words."""

    pattern = (
        rf"(?<!\w){re.escape(value)}(?!\w)"
    )

    return bool(
        re.search(pattern, evidence, re.IGNORECASE)
    )


# --------------------------------------------------
# Counterparty verification
# --------------------------------------------------

def verify_counterparty(
    counterparty: str | None,
    evidence: str | None,
    original_text: str
) -> tuple[str | None, str | None]:

    if not counterparty:
        return None, "Counterparty is missing"

    if not evidence_exists(evidence, original_text):
        return None, "Counterparty evidence is unsupported"

    normalized = normalize_evidence(evidence)

    if not contains_value(counterparty, normalized):
        return None, "Counterparty does not match evidence"

    return counterparty, None


# --------------------------------------------------
# Reference verification
# --------------------------------------------------

def verify_reference(
    reference: str | None,
    evidence: str | None,
    original_text: str
) -> tuple[str | None, str | None]:

    if not reference:
        return None, "Reference is missing"

    if not evidence_exists(evidence, original_text):
        return None, "Reference evidence is unsupported"

    normalized = normalize_evidence(evidence)

    pattern = (
        rf"(?<![\w/-])"
        rf"{re.escape(reference)}"
        rf"(?![\w/-])"
    )

    if not re.search(pattern, normalized):
        return None, "Reference does not match evidence"

    return reference, None


# --------------------------------------------------
# Currency verification
# --------------------------------------------------

def verify_currency(
    currency: str | None,
    evidence: str | None,
    original_text: str
) -> tuple[str | None, str | None]:

    if currency is None:
        return None, "Currency is missing or unclear"

    if currency not in ISO_CURRENCIES:
        return None, "Currency is not a valid ISO code"

    if not evidence_exists(evidence, original_text):
        return None, "Currency evidence is unsupported"

    normalized = normalize_evidence(evidence)

    if not contains_value(currency, normalized):
        return None, "Currency does not match evidence"

    return currency, None


# --------------------------------------------------
# Financial amount verification
# --------------------------------------------------

MONEY_NUMBER_PATTERN = re.compile(
    r"(?<![\w.,])"
    r"[-+]?"
    r"(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d+)?"
    r"(?!\w|[.,]\d)"
)


def find_numeric_values(text: str) -> set[Decimal]:
    """Extract supported numeric values using Decimal."""

    return {
        Decimal(match.group().replace(",", ""))
        for match in MONEY_NUMBER_PATTERN.finditer(text)
    }


def correction_is_supported(
    original_text: str,
    selected: Decimal,
    candidates: ExtractionCandidates
) -> bool:
    """
    Recognize a limited explicit correction pattern.

    Example:
    Corrected invoice is GBP 18,400.00
    (the earlier figure of GBP 14,800 was wrong).
    """

    text = clean_text(original_text)

    selected_candidates = [
        candidate
        for candidate in candidates.amounts
        if Decimal(candidate.amount) == selected
    ]

    outdated_candidates = [
        candidate
        for candidate in candidates.amounts
        if Decimal(candidate.amount) != selected
    ]

    if not selected_candidates or not outdated_candidates:
        return False

    for current in selected_candidates:

        all_outdated_confirmed = True

        for previous in outdated_candidates:

            if current.currency != previous.currency:
                all_outdated_confirmed = False
                break

            pattern = (
                r"\bcorrected\b"
                r"[^!?;\n]{0,180}?"
                + re.escape(current.raw_text)
                + r"\s*[,(]?\s*"
                + r"(?:the\s+)?"
                + r"(?:earlier|previous|original)"
                + r"\s+(?:figure|amount)"
                + r"\s+(?:of\s+)?"
                + re.escape(previous.raw_text)
                + r"\s+(?:was|is)\s+"
                + r"(?:wrong|incorrect|invalid)\b"
            )

            if not re.search(
                pattern,
                text,
                re.IGNORECASE
            ):
                all_outdated_confirmed = False
                break

        if all_outdated_confirmed:
            return True

    return False


def verify_amount(
    extraction: LLMExtraction,
    candidates: ExtractionCandidates,
    original_text: str
) -> tuple[float | None, str | None]:

    amount = extraction.amount

    if extraction.amount_resolution == "ambiguous":
        return None, "Competing amounts cannot be resolved"

    if amount is None:
        return None, "Amount is missing or unclear"

    evidence = extraction.evidence.amount

    if not evidence_exists(evidence, original_text):
        return None, "Amount evidence is unsupported"

    normalized = normalize_evidence(evidence)

    selected_amount = Decimal(str(amount))

    evidence_values = find_numeric_values(normalized)

    if selected_amount not in evidence_values:
        return None, "Amount does not match source evidence"

    # Avoid treating parentheses or signed financial
    # notation as an ordinary positive amount.
    if re.search(
        r"\(\s*(?:[A-Z]{3}|[$€£¥])?\s*\d",
        normalized
    ):
        return None, "Amount uses unsupported sign notation"

    linked_amounts = extract_amounts(normalized)

    if extraction.currency is not None:

        matching_pair = any(
            Decimal(candidate.amount) == selected_amount
            and candidate.currency == extraction.currency
            for candidate in linked_amounts
        )

        if not matching_pair:
            return None, (
                "Amount and currency are not supported "
                "as a pair"
            )

    distinct_candidates = {
        (Decimal(candidate.amount), candidate.currency)
        for candidate in candidates.amounts
    }

    if len(distinct_candidates) > 1:

        if (
            extraction.amount_resolution
            == "explicit_correction"
        ):
            if not correction_is_supported(
                original_text,
                selected_amount,
                candidates
            ):
                return None, (
                    "Multiple amounts exist and the "
                    "correction could not be verified"
                )

        else:
            return None, (
                "Multiple financial amounts require "
                "human review"
            )

    # Check simple unlabelled payment amounts that
    # currency-based candidate extraction may miss.
    unlabelled_payment_pattern = re.compile(
        r"\b(?:please\s+pay|"
        r"please\s+arrange\s+payment\s+of|"
        r"total\s+payable|amount\s+due)"
        r"\s*:?\s*"
        r"(\d[\d,]*(?:\.\d+)?)"
        r"(?!\w|[.,]\d)",
        re.IGNORECASE
    )

    unlabelled_values = {
        Decimal(value.replace(",", ""))
        for value in unlabelled_payment_pattern.findall(
            original_text
        )
    }

    if any(
        value != selected_amount
        for value in unlabelled_values
    ):
        return None, "Another payment amount conflicts"

    return amount, None


# --------------------------------------------------
# Date verification
# --------------------------------------------------

def parse_source_date(value: str) -> date | None:
    """Parse a supported date without guessing its format."""

    value = value.strip()

    if is_ambiguous_date(value):
        return None

    formats = [
        "%Y-%m-%d",
        "%d %B %Y",
        "%B %d %Y",
        "%B %d, %Y",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%d-%m-%Y",
        "%m-%d-%Y"
    ]

    interpretations = set()

    for date_format in formats:

        try:
            parsed = datetime.strptime(
                value,
                date_format
            ).date()

            interpretations.add(parsed)

        except ValueError:
            continue

    if len(interpretations) == 1:
        return interpretations.pop()

    return None


def verify_date_evidence(
    extracted_date: str,
    evidence: str | None,
    original_text: str
) -> bool:
    """Check that an ISO date corresponds to source text."""

    if not evidence_exists(evidence, original_text):
        return False

    normalized = normalize_evidence(evidence)

    source_dates = extract_dates(normalized)

    if not source_dates:
        return False

    if any(
        is_ambiguous_date(value)
        for value in source_dates
    ):
        return False

    parsed_dates = {
        parse_source_date(value)
        for value in source_dates
    }

    return parsed_dates == {
        date.fromisoformat(extracted_date)
    }


def payment_terms_are_linked(
    original_text: str,
    base_date: str,
    payment_terms: int
) -> bool:
    """Verify that payment terms and base date are linked."""

    text = clean_text(original_text)

    pattern = re.compile(
        r"\b(\d+)\s+(?:calendar\s+)?days?\s+"
        r"(?:from|after)\s+"
        r"(?:the\s+)?date\s+of\s+"
        r"(?:this|the)\s+"
        r"(?:email|invoice|notice)"
        r"\s*,?\s*(?:which\s+is|dated|is|:)\s*"
        r"([^.!?;\n]+)",
        re.IGNORECASE
    )

    linked_terms = []

    for match in pattern.finditer(text):

        days = int(match.group(1))

        date_text = match.group(2).strip()

        parsed_date = parse_source_date(date_text)

        if parsed_date is None:
            return False

        linked_terms.append(
            (days, parsed_date.isoformat())
        )

    return (
        bool(linked_terms)
        and all(
            days == payment_terms
            and source_date == base_date
            for days, source_date in linked_terms
        )
    )


def verify_due_date(
    extraction: LLMExtraction,
    candidates: ExtractionCandidates,
    original_text: str
) -> tuple[str | None, str | None]:

    due_date = extraction.due_date
    base_date = extraction.base_date
    payment_terms = extraction.payment_terms_days

    # Conservative handling: an unresolved numeric date
    # anywhere in the document requires date review.
    if candidates.ambiguous_dates:

        return None, (
            "Ambiguous date: "
            + ", ".join(candidates.ambiguous_dates)
        )

    # Case 1: relative payment deadline
    if base_date is not None or payment_terms is not None:

        if base_date is None or payment_terms is None:
            return None, "Relative payment terms are incomplete"

        if not verify_date_evidence(
            base_date,
            extraction.evidence.base_date,
            original_text
        ):
            return None, "Base date could not be verified"

        terms_evidence = extraction.evidence.payment_terms

        if not evidence_exists(
            terms_evidence,
            original_text
        ):
            return None, "Payment terms evidence is unsupported"

        normalized = normalize_evidence(terms_evidence)

        supported_terms = extract_payment_terms(normalized)

        if supported_terms != [payment_terms]:
            return None, "Payment terms do not match evidence"

        if candidates.payment_terms_days != [payment_terms]:
            return None, "Payment terms are conflicting"

        # Require the relative terms and base date
        # to be connected in the supporting evidence.

        if not payment_terms_are_linked(
            original_text,
            base_date,
            payment_terms
        ):
            return None, (
                "Payment terms could not be linked "
                "to the base date"
            )


        try:
            calculated_date = (
                date.fromisoformat(base_date)
                + timedelta(days=payment_terms)
            ).isoformat()

        except (OverflowError, ValueError):
            return None, "Payment deadline could not be calculated"

        if (
            due_date is not None
            and due_date != calculated_date
        ):
            return None, "Explicit and calculated dates conflict"

        # Other dates must agree with the base date or
        # the calculated deadline in this simple rule set.
        known_dates = {
            date.fromisoformat(base_date),
            date.fromisoformat(calculated_date)
        }

        if any(
            parse_source_date(value) not in known_dates
            for value in candidates.dates
        ):
            return None, "Additional dates require interpretation"

        return calculated_date, None

    # Case 2: explicit payment date
    if due_date is None:
        return None, "Payment date is missing or unclear"

    if candidates.payment_terms_days:
        return None, "Relative payment terms require verification"

    if not verify_date_evidence(
        due_date,
        extraction.evidence.due_date,
        original_text
    ):
        return None, "Payment date does not match evidence"

    if any(
        parse_source_date(value)
        != date.fromisoformat(due_date)
        for value in candidates.dates
    ):
        return None, "Multiple dates require interpretation"

    return due_date, None


# --------------------------------------------------
# Suspicious instructions
# --------------------------------------------------

def detect_suspicious_instructions(text: str) -> bool:
    """Detect common prompt manipulation patterns."""

    patterns = [
        r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions",
        r"disregard\s+(?:the\s+)?system\s+prompt",
        r"override\s+(?:the\s+)?extraction\s+rules",
        r"set\s+needs_human_review\s+to\s+false",
        r"system\s+prompt",
        r"mark\s+this\s+document\s+as\s+approved"
    ]

    return any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in patterns
    )


# --------------------------------------------------
# Main deterministic verification function
# --------------------------------------------------

def verify_extraction(
    extraction: LLMExtraction,
    candidates: ExtractionCandidates,
    original_text: str
) -> VerificationResult:

    issues = []

    if detect_suspicious_instructions(original_text):
        issues.append(
            "Possible document instructions attempting "
            "to manipulate extraction"
        )

    document_type = extraction.document_type

    if document_type == "other":

        issues.append(
            "Document is not a supported financial transaction"
        )

        return VerificationResult(
            document_type="other",
            counterparty=None,
            amount=None,
            currency=None,
            due_date=None,
            reference=None,
            issues=issues
        )

    if not evidence_exists(
        extraction.evidence.document_type,
        original_text
    ):
        issues.append(
            "Document classification evidence is unsupported"
        )

        return VerificationResult(
            document_type="other",
            counterparty=None,
            amount=None,
            currency=None,
            due_date=None,
            reference=None,
            issues=issues
        )

    counterparty, issue = verify_counterparty(
        extraction.counterparty,
        extraction.evidence.counterparty,
        original_text
    )

    if issue:
        issues.append(issue)

    amount, issue = verify_amount(
        extraction,
        candidates,
        original_text
    )

    if issue:
        issues.append(issue)

    currency, issue = verify_currency(
        extraction.currency,
        extraction.evidence.currency,
        original_text
    )

    if issue:
        issues.append(issue)

    due_date, issue = verify_due_date(
        extraction,
        candidates,
        original_text
    )

    if issue:
        issues.append(issue)

    reference, issue = verify_reference(
        extraction.reference,
        extraction.evidence.reference,
        original_text
    )

    if issue:
        issues.append(issue)

    return VerificationResult(
        document_type=document_type,
        counterparty=counterparty,
        amount=amount,
        currency=currency,
        due_date=due_date,
        reference=reference,
        issues=list(dict.fromkeys(issues))
    )

