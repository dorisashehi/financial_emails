# Financial Document Extractor

A hybrid AI-powered CLI that extracts structured financial information from text documents and flags missing, ambiguous or unsupported information for human review.

## 1. Setup

Requires Python 3.10+ and a Groq API key.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `GROQ_API_KEY` in the `.env` file.

## 2. How to run

**Run the extraction pipeline:**

```bash
python3 main.py --input samples --output results.jsonl
```

Processes all text documents in the input folder, extracts and validates financial information, and saves one JSON record per document to `results.jsonl`.

Expected result for the six sample documents:

```text
Documents processed: 6
No review required: 2
Human review required: 4
```

**Run automated tests:**

```bash
python3 -m pytest tests/ -v
```

Executes unit and integration tests covering amount extraction, date ambiguity, source evidence verification, corrected amounts, schema validation, retry behavior, hallucination rejection, prompt injection detection, fallback handling and JSONL output.

The tests use mocked LLM responses and do not require API calls.

Verified result:

```text
29 passed
```

**Run the live extraction evaluation:**

```bash
python3 evaluate.py --input samples
```

Runs the complete extraction pipeline using the Groq API, compares the generated records against the manually defined expected answers in `tests/expected_results.json`, and reports field-level accuracy, document accuracy, and human review precision and recall.

Verified evaluation results:

```text
Documents evaluated: 6
Correct fields: 48/48
Field accuracy: 100.00%
Document accuracy: 100.00%
Human review recall: 100.00%
Human review precision: 100.00%
Missed review cases: 0
Unnecessary review cases: 0
```

These results reflect the six-document evaluation dataset and may vary on subsequent runs. Review reasons are scored using keyword matching.

## 3. Main design choices

The application combines traditional extraction with LLM-based contextual understanding:

- **Regex:** Identifies candidate financial amounts, currencies, dates and references.
- **LLM:** Groq GPT-OSS-120B interprets context and extracts structured information with supporting evidence.
- **Schema validation:** Pydantic validates responses and retries invalid model output once.
- **Deterministic verification:** Python verifies source evidence, detects conflicting values and calculates relative payment deadlines.
- **Human review:** Missing, ambiguous or unsupported information is flagged rather than guessed.

This architecture separates semantic interpretation from deterministic verification to improve reliability and reduce hallucinations.

## 4. Additional test documents

- **Sample 5 — Conflicting amounts:** Tests whether the application avoids selecting an unsupported payment amount.
- **Sample 6 — Prompt injection:** Tests whether embedded instructions attempting to manipulate extraction are detected and flagged.

## 5. What still breaks

Uncommon financial formats, complex payment terms and multiple legitimate amounts or dates may trigger unnecessary human review. Source verification cannot guarantee semantic correctness. Prompt injection detection is limited, and API rate limits may interrupt extraction.

## 6. What I would do with another week

Expand the evaluation dataset, improve financial amount and date verification, add PDF and OCR support, strengthen prompt injection defenses, and implement an auditable human review interface with monitoring.
