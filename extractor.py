
import json
import os

from dotenv import load_dotenv
from groq import Groq
import time
from groq import RateLimitError
from preprocessor import Document
from candidate_extractor import ExtractionCandidates
from schemas import LLMExtraction
from prompts import SYSTEM_PROMPT


from pathlib import Path

load_dotenv(
    dotenv_path=Path(__file__).resolve().parent / ".env",
    override=True
)

class ExtractionError(Exception):
    """Raised when the LLM returns no usable extraction."""


class LLMExtractor:
    """Extract financial information using Groq's LLM API."""

    def __init__(
        self,
        model: str | None = None,
        client: Groq | None = None
    ):

        self.model = (
            model or os.getenv(
                "GROQ_MODEL",
                "openai/gpt-oss-120b"
            )
        ).strip()

        print(f"Using Groq model: {self.model!r}")

        if client is not None:
            self.client = client

        else:
            api_key = os.getenv("GROQ_API_KEY")

            if not api_key:
                raise ValueError(
                    "GROQ_API_KEY is not configured."
                )

            self.client = Groq(
                api_key=api_key,
                timeout=30.0,
                max_retries=0
            )

    def request_with_rate_limit(self, **kwargs):

        """Retry a rate-limited request once."""

        for attempt in range(2):

            try:
                return self.client.chat.completions.create(
                    **kwargs
                )

            except RateLimitError as error:

                if attempt == 1:
                    raise

                retry_after = float(
                    error.response.headers.get(
                        "retry-after", "60"
                    )
                )

                # Avoid blocking processing for long-term limits.
                if retry_after > 60:
                    raise

                print(
                    f"Rate limit reached. Retrying in "
                    f"{retry_after:.1f} seconds."
                )

                time.sleep(max(1, retry_after) + 1)

    def build_input(
        self,
        document: Document,
        candidates: ExtractionCandidates
    ) -> str:
        """Build the input containing text and candidate values."""

        payload = {
            "original_document": document.original_text,
            "traditional_candidates": candidates.to_dict()
        }

        return json.dumps(
            payload,
            ensure_ascii=False,
            indent=2
        )

    def extract(
        self,
        document: Document,
        candidates: ExtractionCandidates
    ) -> LLMExtraction:
        """Send the document to Groq for contextual extraction."""

        if document.error:
            raise ExtractionError(
                "Document could not be loaded."
            )

        user_input = self.build_input(
            document,
            candidates
        )

        response = self.request_with_rate_limit(

            model=self.model,

            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": user_input
                }
            ],

            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "financial_document_extraction",
                    "strict": True,
                    "schema": LLMExtraction.model_json_schema()
                }
            },

            temperature=0,

            reasoning_effort="low",
            max_completion_tokens=2048
        )

        if not response.choices:
            raise ExtractionError(
                "Groq returned no response choices."
            )

        choice = response.choices[0]

        if choice.finish_reason != "stop":
            raise ExtractionError(
                "Groq response did not complete normally."
            )

        content = choice.message.content

        if not content or not content.strip():
            raise ExtractionError(
                "Groq returned an empty response."
            )

        # Parse JSON and validate against the Pydantic schema.
        return LLMExtraction.model_validate_json(content)
