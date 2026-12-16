
import argparse
import logging
import json
from output import save_results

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

    logging.getLogger("httpx").setLevel(
        logging.WARNING
    )

    parser = argparse.ArgumentParser(
        description="Hybrid financial document extractor"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("samples"),
        help="Folder containing text documents"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results.jsonl"),
        help="Path to the output JSONL file"
    )

    args = parser.parse_args()

    documents = load_documents(args.input)

    if not documents:
        logger.warning("No text documents found.")
        return

    # Prevent accidentally overwriting an input document.
    if args.output.suffix.lower() != ".jsonl":
        parser.error("Output file must have a .jsonl extension.")

    try:
        extractor = LLMExtractor()

    except ValueError:
        extractor = None
        logger.error("Groq configuration is missing.")

    results = []

    for document in documents:

        print("\n" + "=" * 60)
        print(f"Processing: {document.filename}")
        print("=" * 60)

        if extractor is None:

            record = create_fallback_record(
                "Groq API configuration is missing"
            )

        else:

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

    # Stage 7: Save all validated records.
    save_results(
        results,
        args.output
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

    print(
        f"Output saved to: {args.output.resolve()}"
    )


if __name__ == "__main__":
    main()
