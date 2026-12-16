
from typing import Literal
from pydantic import BaseModel, ConfigDict


DocumentType = Literal[
    "capital_call",
    "distribution_notice",
    "invoice",
    "other"
]


class FieldEvidence(BaseModel):
    """Supporting source text for extracted fields."""

    model_config = ConfigDict(extra="forbid")

    document_type: str | None
    counterparty: str | None
    amount: str | None
    currency: str | None
    due_date: str | None
    reference: str | None
    base_date: str | None
    payment_terms: str | None


class LLMExtraction(BaseModel):
    """Internal structured response from the LLM."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True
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


class FinancialDocument(BaseModel):
    """Final output schema required by Lepercq."""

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
