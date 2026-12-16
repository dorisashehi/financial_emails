
import argparse
import logging
import json

from pathlib import Path

from preprocessor import load_documents
from candidate_extractor import extract_candidates
from extractor import LLMExtractor


logger = logging.getLogger(__name__)


def main():

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s"
    )

    parser = argparse.ArgumentParser(
        description="Hybrid financial document extractor"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("samples"),
        help="Folder containing financial text documents"
    )

    args = parser.parse_args()

    documents = load_documents(args.input)

    if not documents:
        logger.warning("No text documents found.")
        return

    extractor = LLMExtractor()

    for document in documents:

        print("\n" + "=" * 60)
        print(f"Processing: {document.filename}")
        print("=" * 60)

        if document.error:
            logger.warning(
                "Document requires review: %s",
                document.filename
            )
            continue

        # Stage 2: Traditional candidate extraction
        candidates = extract_candidates(
            document.cleaned_text
        )

        print("\nTraditional candidates:")

        print(
            json.dumps(
                candidates.to_dict(),
                indent=2,
                ensure_ascii=False
            )
        )

        # Stage 3: LLM contextual extraction
        try:

            result = extractor.extract(
                document,
                candidates
            )

            print("\nLLM extraction:")

            print(
                result.model_dump_json(indent=2)
            )

        except Exception as error:

            # Avoid logging full API responses or document data.
            logger.error(
                "Extraction failed for %s: %s",
                document.filename,
                type(error).__name__
            )


if __name__ == "__main__":
    main()
