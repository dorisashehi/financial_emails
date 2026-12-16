
import argparse
import logging
import json

from pathlib import Path

from groq import (
    RateLimitError,
    AuthenticationError,
    APIError
)

from pydantic import ValidationError

from preprocessor import load_documents, Document
from candidate_extractor import extract_candidates

from extractor import LLMExtractor, ExtractionError

from validators import verify_extraction

from review import (
    make_final_record,
    create_fallback_record
)

from schemas import FinancialDocument


logger = logging.getLogger(__name__)


def process_document(
    document: Document,
    extractor: LLMExtractor
) -> FinancialDocument:
    """Execute the complete extraction pipeline."""

    # Stage 1: Document ingestion
    if document.error:

        return create_fallback_record(
            "Document could not be read or was empty"
        )

    try:

        # Stage 2: Traditional candidate extraction
        candidates = extract_candidates(
            document.cleaned_text
        )

        logger.debug(
            "Traditional extraction completed for %s.",
            document.filename
        )

        # Stage 3 and 4:
        # LLM extraction, schema validation and retry
        extraction = extractor.extract(
            document,
            candidates
        )

        # Stage 5: Deterministic verification
        verification = verify_extraction(
            extraction,
            candidates,
            document.original_text
        )

        # Stage 6: Human-in-the-loop decision
        final_record = make_final_record(
            extraction,
            verification
        )

        # Explicit final schema validation
        return FinancialDocument.model_validate(
            final_record.model_dump()
        )

    except RateLimitError:

        logger.warning(
            "Groq rate limit exceeded for %s.",
            document.filename
        )

        return create_fallback_record(
            "Groq rate limit prevented extraction"
        )

    except AuthenticationError:

        logger.error(
            "Groq authentication failed."
        )

        return create_fallback_record(
            "API authentication prevented extraction"
        )

    except ExtractionError:

        logger.warning(
            "Extraction failed for %s.",
            document.filename
        )

        return create_fallback_record(
            "Model output remained unusable after retry"
        )

    except ValidationError:

        logger.warning(
            "Final schema validation failed for %s.",
            document.filename
        )

        return create_fallback_record(
            "Final record failed schema validation"
        )

    except APIError as error:

        logger.error(
            "Groq API failure for %s: %s",
            document.filename,
            type(error).__name__
        )

        return create_fallback_record(
            "API failure prevented extraction"
        )

    except Exception as error:

        logger.error(
            "Unexpected processing error for %s: %s",
            document.filename,
            type(error).__name__
        )

        return create_fallback_record(
            "Unexpected document processing failure"
        )


def main():

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s"
    )

    # Reduce unnecessary SDK request logging.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(
        description="Hybrid financial document extractor"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("samples"),
        help="Folder containing text documents"
    )

    args = parser.parse_args()

    documents = load_documents(args.input)

    if not documents:

        logger.warning("No text documents found.")
        return

    try:
        extractor = LLMExtractor()

    except ValueError:

        logger.error("Groq configuration is missing.")

        for document in documents:
            record = create_fallback_record(
                "Groq API configuration is missing"
            )

            print(f"\nProcessing: {document.filename}")
            print(record.model_dump_json(indent=2))

        return

    results = []

    for document in documents:

        print("\n" + "=" * 60)
        print(f"Processing: {document.filename}")
        print("=" * 60)

        record = process_document(
            document,
            extractor
        )

        results.append(record)

        print(
            json.dumps(
                record.model_dump(),
                indent=2,
                ensure_ascii=False
            )
        )

    review_count = sum(
        record.needs_human_review
        for record in results
    )

    print("\n" + "=" * 60)
    print("PROCESSING SUMMARY")
    print("=" * 60)

    print(f"Documents processed: {len(results)}")

    print(
        f"No review required: "
        f"{len(results) - review_count}"
    )

    print(
        f"Human review required: {review_count}"
    )


if __name__ == "__main__":
    main()
