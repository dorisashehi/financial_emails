
from schemas import LLMExtraction, FinancialDocument
from validators import VerificationResult


def create_review_reason(issues: list[str]) -> str | None:
    """Combine detected problems into one concise reason."""

    unique_issues = list(dict.fromkeys(
        issue.strip().rstrip(".")
        for issue in issues
        if issue and issue.strip()
    ))

    if not unique_issues:
        return None

    return "; ".join(unique_issues) + "."


def make_final_record(
    extraction: LLMExtraction,
    verification: VerificationResult
) -> FinancialDocument:
    """Combine AI uncertainty and deterministic findings."""

    issues = list(verification.issues)

    if extraction.needs_human_review:

        model_reason = (
            extraction.review_reason
            or "The model reported unresolved uncertainty"
        )

        duplicate_date_issue = (
            "ambiguous" in model_reason.lower()
            and "date" in model_reason.lower()
            and any(
                "ambiguous date" in issue.lower()
                for issue in issues
            )
        )

        if not duplicate_date_issue:
            issues.append(model_reason)

    required_fields = {
        "counterparty": verification.counterparty,
        "amount": verification.amount,
        "currency": verification.currency,
        "due date": verification.due_date,
        "reference": verification.reference
    }

    if verification.document_type != "other":

        missing_fields = [
            field
            for field, value in required_fields.items()
            if value is None or value == ""
        ]

        # Normally, verification already explains
        # missing fields. This is a final safeguard.
        if missing_fields and not issues:

            issues.append(
                "Missing or unverified fields: "
                + ", ".join(missing_fields)
            )

    else:

        if not issues:
            issues.append(
                "Document is not a supported "
                "financial transaction"
            )

    needs_human_review = bool(issues)

    review_reason = create_review_reason(issues)

    return FinancialDocument(
        document_type=verification.document_type,
        counterparty=verification.counterparty,
        amount=verification.amount,
        currency=verification.currency,
        due_date=verification.due_date,
        reference=verification.reference,
        needs_human_review=needs_human_review,
        review_reason=review_reason
    )


def create_fallback_record(
    reason: str
) -> FinancialDocument:
    """Create a valid record when extraction cannot finish."""

    return FinancialDocument(
        document_type="other",
        counterparty=None,
        amount=None,
        currency=None,
        due_date=None,
        reference=None,
        needs_human_review=True,
        review_reason=create_review_reason([reason])
    )
