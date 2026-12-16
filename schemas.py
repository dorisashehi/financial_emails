
import re
import pycountry

from datetime import date
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    field_validator,
    model_validator
)


DocumentType = Literal[
    "capital_call",
    "distribution_notice",
    "invoice",
    "other"
]


ISO_CURRENCIES = {
    currency.alpha_3
    for currency in pycountry.currencies
}


def validate_iso_date(value: str | None) -> str | None:
    """Validate date format and calendar validity."""

    if value is None:
        return None

    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("Date must use YYYY-MM-DD format.")

    try:
        date.fromisoformat(value)

    except ValueError:
        raise ValueError("Date is not a valid calendar date.")

    return value


class FieldEvidence(BaseModel):
    """Supporting source text for extracted fields."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    document_type: str | None
    counterparty: str | None
    amount: str | None
    currency: str | None
    due_date: str | None
    reference: str | None
    base_date: str | None
    payment_terms: str | None


class LLMExtraction(BaseModel):
    """Internal response returned by the LLM."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )

    document_type: DocumentType
    counterparty: str | None
    amount: float | None
    currency: str | None
    due_date: str | None
    reference: str | None
    base_date: str | None
    payment_terms_days: int | None

    amount_resolution: Literal[
        "single",
        "explicit_correction",
        "resolved_by_context",
        "ambiguous",
        "missing"
    ]

    evidence: FieldEvidence

    needs_human_review: bool
    review_reason: str | None

    @field_validator("due_date", "base_date")
    @classmethod
    def check_dates(cls, value):
        return validate_iso_date(value)

    @field_validator("currency")
    @classmethod
    def check_currency(cls, value):

        if value is not None and value not in ISO_CURRENCIES:
            raise ValueError("Invalid ISO currency code.")

        return value

    @field_validator("payment_terms_days")
    @classmethod
    def check_payment_terms(cls, value):

        if value is not None and value < 0:
            raise ValueError("Payment terms cannot be negative.")

        return value

    @field_validator(
        "counterparty",
        "reference",
        "review_reason"
    )
    @classmethod
    def check_non_empty_strings(cls, value):

        if value is not None and not value.strip():
            raise ValueError("Empty strings must be null.")

        return value

    @model_validator(mode="after")
    def check_consistency(self):

        if (
            self.needs_human_review
            and not self.review_reason
        ):
            raise ValueError(
                "Flagged records require a review reason."
            )

        if (
            not self.needs_human_review
            and self.review_reason is not None
        ):
            raise ValueError(
                "Review reason must be null when review "
                "is not required."
            )

        if (
            self.amount_resolution in ("ambiguous", "missing")
            and self.amount is not None
        ):
            raise ValueError(
                "Ambiguous or missing amounts must be null."
            )

        return self


class FinancialDocument(BaseModel):
    """Final eight-field output required by Lepercq."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )

    document_type: DocumentType
    counterparty: str | None
    amount: float | None
    currency: str | None
    due_date: str | None
    reference: str | None
    needs_human_review: bool
    review_reason: str | None

    @field_validator("due_date")
    @classmethod
    def check_date(cls, value):
        return validate_iso_date(value)

    @field_validator("currency")
    @classmethod
    def check_currency(cls, value):

        if value is not None and value not in ISO_CURRENCIES:
            raise ValueError("Invalid ISO currency code.")

        return value

    @model_validator(mode="after")
    def check_review_consistency(self):

        financial_fields = [
            self.counterparty,
            self.amount,
            self.currency,
            self.due_date,
            self.reference
        ]

        has_missing_fields = any(
            value is None or value == ""
            for value in financial_fields
        )

        if (
            has_missing_fields
            or self.document_type == "other"
        ) and not self.needs_human_review:
            raise ValueError(
                "Incomplete or unsupported documents "
                "require human review."
            )

        if (
            self.needs_human_review
            and not (
                self.review_reason
                and self.review_reason.strip()
            )
        ):
            raise ValueError(
                "Flagged records require a review reason."
            )

        if (
            not self.needs_human_review
            and self.review_reason is not None
        ):
            raise ValueError(
                "Review reason must be null."
            )

        return self
