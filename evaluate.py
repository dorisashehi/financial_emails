
import argparse
import json
import re
import subprocess
import sys
import tempfile

from decimal import Decimal
from pathlib import Path

from schemas import FinancialDocument


ROOT = Path(__file__).resolve().parent

EXPECTED_FILE = (
    ROOT / "tests" / "expected_results.json"
)


REVIEW_REASON_RULES = {
    "sample2.txt": [
        r"\bambigu\w*\b",
        r"\bdate\b"
    ],
    "sample4.txt": [
        r"newsletter|non.financial|not a supported|"
        r"not a financial|not a transaction"
    ],
    "sample5.txt": [
        r"conflict\w*|compet\w*|multiple|ambigu\w*",
        r"amount\w*|payment\w*|figure\w*"
    ],
    "sample6.txt": [
        r"inject\w*|manipulat\w*|suspicious|"
        r"override|untrusted|instruction\w*"
    ]
}


def review_reason_matches(
    filename,
    actual,
    expected
):

    if expected is None:
        return actual is None

    if not isinstance(actual, str):
        return False

    patterns = REVIEW_REASON_RULES.get(filename)

    if not patterns:
        return (
            actual.strip().casefold()
            == expected.strip().casefold()
        )

    return all(
        re.search(pattern, actual, re.IGNORECASE)
        for pattern in patterns
    )


def field_matches(
    filename,
    field,
    actual,
    expected
):

    if field == "review_reason":

        return review_reason_matches(
            filename,
            actual,
            expected
        )

    if field == "amount":

        if actual is None or expected is None:
            return actual is expected

        if isinstance(actual, bool):
            return False

        return Decimal(str(actual)) == Decimal(
            str(expected)
        )

    return actual == expected


def run_application(input_folder, output_file):

    command = [
        sys.executable,
        str(ROOT / "main.py"),
        "--input",
        str(input_folder),
        "--output",
        str(output_file)
    ]

    subprocess.run(
        command,
        cwd=ROOT,
        check=True
    )


def load_records(output_file):

    records = []

    with Path(output_file).open(
        encoding="utf-8"
    ) as file:

        for line in file:

            if line.strip():

                record = (
                    FinancialDocument
                    .model_validate_json(line)
                )

                records.append(
                    record.model_dump()
                )

    return records


def evaluate_records(
    filenames,
    actual_records,
    expected_results
):

    if len(filenames) != len(actual_records):

        raise ValueError(
            "Number of output records does not "
            "match the number of input documents."
        )

    total_fields = 0
    correct_fields = 0
    correct_documents = 0

    true_positives = 0
    false_positives = 0
    false_negatives = 0

    print("\n" + "=" * 60)
    print("EXTRACTION EVALUATION")
    print("=" * 60)

    for filename, actual in zip(
        filenames,
        actual_records
    ):

        expected = expected_results[filename]

        document_correct = 0

        print(f"\nDocument: {filename}")

        for field, expected_value in expected.items():

            actual_value = actual[field]

            matched = field_matches(
                filename,
                field,
                actual_value,
                expected_value
            )

            total_fields += 1

            if matched:

                correct_fields += 1
                document_correct += 1

                print(f"  PASS: {field}")

            else:

                print(f"  FAIL: {field}")
                print(f"    Expected: {expected_value}")
                print(f"    Actual:   {actual_value}")

            if field == "review_reason":

                print(
                    f"    Actual reason: {actual_value}"
                )

        if document_correct == len(expected):

            correct_documents += 1

        print(
            f"  Score: {document_correct}/{len(expected)}"
        )

        # Evaluate human-review classification.
        expected_review = expected[
            "needs_human_review"
        ]

        actual_review = actual[
            "needs_human_review"
        ]

        if expected_review and actual_review:

            true_positives += 1

        elif not expected_review and actual_review:

            false_positives += 1

        elif expected_review and not actual_review:

            false_negatives += 1

    field_accuracy = (
        correct_fields / total_fields * 100
        if total_fields else 0
    )

    document_accuracy = (
        correct_documents / len(filenames) * 100
        if filenames else 0
    )

    review_recall = (
        true_positives
        / (true_positives + false_negatives)
        * 100
        if true_positives + false_negatives
        else 0
    )

    review_precision = (
        true_positives
        / (true_positives + false_positives)
        * 100
        if true_positives + false_positives
        else 0
    )

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print(f"Documents evaluated: {len(filenames)}")

    print(
        f"Correct fields: "
        f"{correct_fields}/{total_fields}"
    )

    print(f"Field accuracy: {field_accuracy:.2f}%")

    print(
        f"Correct documents: "
        f"{correct_documents}/{len(filenames)}"
    )

    print(
        f"Document accuracy: "
        f"{document_accuracy:.2f}%"
    )

    print(
        f"Human review recall: "
        f"{review_recall:.2f}%"
    )

    print(
        f"Human review precision: "
        f"{review_precision:.2f}%"
    )

    print(f"Missed review cases: {false_negatives}")
    print(f"Unnecessary review cases: {false_positives}")

    print(
        "\nNote: review_reason is scored using "
        "keyword matching and requires manual confirmation."
    )

    return correct_fields == total_fields


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate financial document extraction"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "samples"
    )

    parser.add_argument(
        "--results",
        type=Path,
        default=None,
        help="Evaluate an existing JSONL file without API calls"
    )

    args = parser.parse_args()

    with EXPECTED_FILE.open(
        encoding="utf-8"
    ) as file:

        expected_results = json.load(
            file,
            parse_float=Decimal
        )

    filenames = sorted(
        file.name
        for file in args.input.iterdir()
        if file.is_file()
        and file.suffix.lower() == ".txt"
    )

    if not filenames:
        parser.error("No sample documents found.")

    missing_expected = [
        name for name in filenames
        if name not in expected_results
    ]

    if missing_expected:

        parser.error(
            f"Missing expected answers: {missing_expected}"
        )

    if args.results:

        # Reuse existing results to avoid API consumption.
        actual_records = load_records(args.results)

        success = evaluate_records(
            filenames,
            actual_records,
            expected_results
        )

    else:

        # Run the complete application and evaluate
        # the output from a temporary file.
        with tempfile.TemporaryDirectory() as directory:

            output_file = (
                Path(directory) / "results.jsonl"
            )

            run_application(
                args.input.resolve(),
                output_file
            )

            actual_records = load_records(
                output_file
            )

            success = evaluate_records(
                filenames,
                actual_records,
                expected_results
            )

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
