
import json
import pytest

from unittest.mock import Mock

from preprocessor import Document, clean_text
from candidate_extractor import extract_candidates

from extractor import LLMExtractor, ExtractionError
from main import process_document


SOURCE_TEXT = """
Subject: Invoice 1001

Example Advisory LLP requests payment of USD 5,000.

Payment is due on 15 January 2027.

Invoice number: 1001
"""


@pytest.fixture
def document():

    return Document(
        filename="test_invoice.txt",
        original_text=SOURCE_TEXT,
        cleaned_text=clean_text(SOURCE_TEXT)
    )


@pytest.fixture
def valid_response():

    return {
        "document_type": "invoice",
        "counterparty": "Example Advisory LLP",
        "amount": 5000.0,
        "currency": "USD",
        "due_date": "2027-01-15",
        "reference": "1001",
        "base_date": None,
        "payment_terms_days": None,
        "amount_resolution": "single",
        "evidence": {
            "document_type": "Subject: Invoice 1001",
            "counterparty": "Example Advisory LLP",
            "amount": "USD 5,000",
            "currency": "USD",
            "due_date": "Payment is due on 15 January 2027.",
            "reference": "Invoice number: 1001",
            "base_date": None,
            "payment_terms": None
        },
        "needs_human_review": False,
        "review_reason": None
    }


def mock_response(data):

    response = Mock()
    choice = Mock()

    choice.finish_reason = "stop"

    choice.message.content = json.dumps(data)

    response.choices = [choice]

    return response


def test_valid_response_without_retry(
    document,
    valid_response
):

    client = Mock()

    client.chat.completions.create.return_value = (
        mock_response(valid_response)
    )

    extractor = LLMExtractor(client=client)

    candidates = extract_candidates(
        document.cleaned_text
    )

    result = extractor.extract(
        document,
        candidates
    )

    assert result.amount == 5000

    assert (
        client.chat.completions.create.call_count == 1
    )


def test_invalid_response_retries_once(
    document,
    valid_response
):

    invalid_response = dict(valid_response)

    # Invalid: amount must be numeric.
    invalid_response["amount"] = "$5,000"

    client = Mock()

    client.chat.completions.create.side_effect = [
        mock_response(invalid_response),
        mock_response(valid_response)
    ]

    extractor = LLMExtractor(client=client)

    candidates = extract_candidates(
        document.cleaned_text
    )

    result = extractor.extract(
        document,
        candidates
    )

    assert result.amount == 5000

    assert (
        client.chat.completions.create.call_count == 2
    )


def test_invalid_response_twice(
    document,
    valid_response
):

    invalid_response = dict(valid_response)

    invalid_response["amount"] = "$5,000"

    client = Mock()

    client.chat.completions.create.return_value = (
        mock_response(invalid_response)
    )

    extractor = LLMExtractor(client=client)

    candidates = extract_candidates(
        document.cleaned_text
    )

    with pytest.raises(ExtractionError):

        extractor.extract(
            document,
            candidates
        )

    assert (
        client.chat.completions.create.call_count == 2
    )


def test_fallback_after_two_invalid_responses(
    document,
    valid_response
):

    invalid_response = dict(valid_response)

    invalid_response["currency"] = "INVALID"

    client = Mock()

    client.chat.completions.create.return_value = (
        mock_response(invalid_response)
    )

    extractor = LLMExtractor(client=client)

    record = process_document(
        document,
        extractor
    )

    assert record.needs_human_review is True
    assert record.amount is None
    assert record.review_reason is not None

    assert (
        client.chat.completions.create.call_count == 2
    )


def test_complete_valid_pipeline(
    document,
    valid_response
):

    client = Mock()

    client.chat.completions.create.return_value = (
        mock_response(valid_response)
    )

    extractor = LLMExtractor(client=client)

    record = process_document(
        document,
        extractor
    )

    assert record.document_type == "invoice"
    assert record.counterparty == "Example Advisory LLP"
    assert record.amount == 5000
    assert record.currency == "USD"
    assert record.due_date == "2027-01-15"
    assert record.reference == "1001"
    assert record.needs_human_review is False
    assert record.review_reason is None


def test_hallucinated_amount_requires_review(
    document,
    valid_response
):

    fabricated_response = dict(valid_response)

    fabricated_response["amount"] = 9000.0

    client = Mock()

    client.chat.completions.create.return_value = (
        mock_response(fabricated_response)
    )

    extractor = LLMExtractor(client=client)

    record = process_document(
        document,
        extractor
    )

    assert record.amount is None
    assert record.needs_human_review is True
    assert record.review_reason is not None


def test_unreadable_document_requires_review():

    document = Document(
        filename="empty.txt",
        original_text="",
        cleaned_text="",
        error="Document is empty"
    )

    extractor = Mock()

    record = process_document(
        document,
        extractor
    )

    assert record.needs_human_review is True
    assert record.amount is None

    extractor.extract.assert_not_called()
