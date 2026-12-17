# Financial Document Extractor

A hybrid financial document extraction CLI that processes text documents, produces structured JSONL records, and flags missing, ambiguous or unsupported information for human review.

## How to run

Requires Python 3.10+ and a Groq API key.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `GROQ_API_KEY` in `.env`, then run:

```bash
python3 main.py --input samples --output results.jsonl
```

Run the automated tests and live extraction evaluation:

```bash
python3 -m pytest tests/ -v
python3 evaluate.py --input samples
```

## Main design choices

I implemented a hybrid approach combining traditional information extraction with LLM-based contextual understanding.

- **Regex extraction:** Identifies candidate amounts, currencies, dates and references.
- **LLM extraction:** Groq GPT-OSS-120B interprets document context, resolves explicit corrections and extracts structured information with supporting evidence.
- **Schema validation:** Pydantic enforces data types and formats, with one retry for invalid model responses.
- **Deterministic verification:** Python verifies source evidence, detects conflicting values and calculates relative payment deadlines.
- **Human review:** Missing, ambiguous or unsupported information is flagged rather than guessed. Failed extractions produce flagged fallback records.

This approach separates semantic interpretation from deterministic verification and reduces reliance on the LLM for financial calculations.

## Testing results

- Automated tests: 29/29 passed.
- Extraction evaluation: 48/48 fields correct across six documents.
- Document accuracy: 100%.
- Human review precision and recall: 100%.

The two additional samples test conflicting payment amounts and prompt injection. These results apply only to the six-document dataset. Review reasons are scored using keyword matching.

## What still breaks

Uncommon date formats, complex payment terms, international number formats and documents containing multiple legitimate financial amounts may require manual review. Source verification cannot guarantee semantic correctness. Prompt injection detection is limited, and API rate limits can interrupt processing.

## What I would do with another week

I would expand the evaluation dataset, improve financial amount and date verification, add PDF and OCR support, strengthen prompt injection defenses, and implement an auditable human review interface. I would also improve monitoring and evaluate the solution with representative financial workflows.
