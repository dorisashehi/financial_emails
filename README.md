# Financial Document Extractor

A hybrid AI automation tool that extracts structured financial information from capital call notices, distribution notices and invoices, while flagging missing or ambiguous information for human review.

## Setup and usage

Requires Python 3.10+ and a Groq API key.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `GROQ_API_KEY` in `.env`. The model is configurable through `GROQ_MODEL`.

Run the extraction pipeline:

```bash
python3 main.py --input samples --output results.jsonl
```

Run automated tests and extraction evaluation:

```bash
python3 -m pytest tests/ -v
python3 evaluate.py --input samples
```

## Design choices

The application combines traditional information extraction with LLM-based contextual understanding:

1. Regex identifies candidate amounts, currencies, dates and references.
2. Groq GPT-OSS interprets the original document and candidate values, returning structured data and source evidence.
3. Pydantic validates the response, with one retry for invalid model output.
4. Deterministic Python rules verify source evidence, detect ambiguity and calculate payment deadlines.
5. Human review rules combine model uncertainty with verification findings.

One validated JSON record is produced per document in sorted filename order. Missing or unsupported values are returned as null. Extraction failures produce flagged fallback records. The `other` category is used for fallback classification because the requested schema has no separate failure category.

This architecture minimizes reliance on the LLM for deterministic operations and avoids unnecessary infrastructure.

## Testing and evaluation

The project includes the four supplied samples, two additional edge cases, mocked API tests and field-level accuracy evaluation. The evaluation also reports human review precision and recall. Free-text review reasons use keyword-based comparison and require manual confirmation.

The application was evaluated against six fictional financial documents: four provided samples and two additional edge cases covering conflicting financial amounts and prompt injection.

**Evaluation results:**

| Metric                     | Result |
| -------------------------- | -----: |
| Automated tests passed     |  29/29 |
| Correctly extracted fields |  48/48 |
| Field-level accuracy       |   100% |
| Document-level accuracy    |   100% |
| Human review precision     |   100% |
| Human review recall        |   100% |
| Missed review cases        |      0 |
| Unnecessary review cases   |      0 |

Automated tests cover schema validation, retry behavior, source verification, hallucinated amounts, ambiguity detection, fallback handling and JSONL serialization.

These results reflect performance on the six-document evaluation dataset and do not establish general accuracy on unseen documents. Free-text review reasons are evaluated using keyword matching and manual inspection.

The application does not send emails, approve transactions or initiate payments.
