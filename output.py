
import json

from pathlib import Path
from schemas import FinancialDocument


def save_results(
    records: list[FinancialDocument],
    output_path: str | Path
) -> None:
    """Save one validated JSON record per document."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    validated_records = [
        FinancialDocument.model_validate(
            record.model_dump()
        )
        for record in records
    ]

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for record in validated_records:

            json_line = json.dumps(
                record.model_dump(),
                ensure_ascii=False,
                allow_nan=False
            )

            file.write(json_line + "\n")
