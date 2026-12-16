
import json
import os
import time
import logging

from pathlib import Path

from dotenv import load_dotenv
from groq import Groq, RateLimitError, APIStatusError
from pydantic import ValidationError

from preprocessor import Document
from candidate_extractor import ExtractionCandidates
from schemas import LLMExtraction
from prompts import SYSTEM_PROMPT


logger = logging.getLogger(__name__)


load_dotenv(
    Path(__file__).resolve().parent / ".env",
    override=True
)


class ExtractionError(Exception):
    """Raised when extraction cannot be completed."""


class LLMExtractor:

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

        if client is not None:
            self.client = client

        else:
            api_key = os.getenv("GROQ_API_KEY", "").strip()

            if not api_key:
                raise ValueError(
                    "GROQ_API_KEY is not configured."
                )

            self.client = Groq(
                api_key=api_key,
                timeout=30.0,
                max_retries=0
            )

    def build_input(
        self,
        document: Document,
        candidates: ExtractionCandidates
    ) -> str:

        payload = {
            "original_document": document.original_text,
            "traditional_candidates": candidates.to_dict()
        }

        return json.dumps(
            payload,
            ensure_ascii=False,
            indent=2
        )

    def request_with_rate_limit(self, **kwargs):
        """Allow one bounded retry for rate limiting."""

        for attempt in range(2):

            try:
                return self.client.chat.completions.create(
                    **kwargs
                )

            except RateLimitError as error:

                if attempt == 1:
                    raise

                try:
                    retry_after = float(
                        error.response.headers.get(
                            "retry-after", "60"
                        )
                    )

                except (TypeError, ValueError):
                    retry_after = 60

                if not 0 <= retry_after <= 60:
                    raise

                logger.warning(
                    "Groq rate limit reached; retrying "
                    "after %.1f seconds.",
                    retry_after
                )

                time.sleep(max(1, retry_after) + 1)

    def request_extraction(
        self,
        user_input: str,
        validation_feedback: str | None = None
    ) -> LLMExtraction:
        """Perform one structured extraction attempt."""

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_input
            }
        ]

        if validation_feedback:

            messages.append({
                "role": "user",
                "content": (
                    "The previous extraction failed validation. "
                    "Analyze the original document again and "
                    "correct these validation issues:\n"
                    f"{validation_feedback}\n"
                    "Do not invent missing information."
                )
            })

        response = self.request_with_rate_limit(
            model=self.model,

            messages=messages,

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
            max_completion_tokens=4096
        )

        if not response.choices:
            raise ExtractionError(
                "Groq returned no response choices."
            )

        choice = response.choices[0]

        if choice.finish_reason != "stop":
            raise ExtractionError(
                "Groq returned an incomplete response."
            )

        content = choice.message.content

        if not content or not content.strip():
            raise ExtractionError(
                "Groq returned an empty response."
            )

        return LLMExtraction.model_validate_json(content)

    def extract(
        self,
        document: Document,
        candidates: ExtractionCandidates
    ) -> LLMExtraction:
        """Validate and retry invalid extraction once."""

        if document.error:
            raise ExtractionError(
                "Document could not be loaded."
            )

        user_input = self.build_input(
            document,
            candidates
        )

        validation_feedback = None

        for attempt in range(2):

            try:

                return self.request_extraction(
                    user_input,
                    validation_feedback
                )

            except ValidationError as error:

                validation_feedback = "; ".join(
                    f"{'.'.join(map(str, issue['loc']))}: "
                    f"{issue['type']}"
                    for issue in error.errors()
                )

                logger.warning(
                    "Schema validation failed for %s "
                    "(attempt %d of 2).",
                    document.filename,
                    attempt + 1
                )

            except ExtractionError as error:

                validation_feedback = str(error)

                logger.warning(
                    "Invalid model response for %s "
                    "(attempt %d of 2).",
                    document.filename,
                    attempt + 1
                )

            except APIStatusError as error:

                body = error.body

                if isinstance(body, dict):
                    details = body.get("error", body)
                else:
                    details = {}

                code = (
                    details.get("code")
                    if isinstance(details, dict)
                    else None
                )

                # Groq may report structured generation
                # failures as HTTP 400 instead of returning
                # invalid JSON directly.
                if (
                    error.status_code == 400
                    and code in {
                        "json_validate_failed",
                        "json_schema_validation_failed"
                    }
                ):
                    validation_feedback = (
                        "Structured JSON generation failed. "
                        "Follow the schema exactly."
                    )

                    logger.warning(
                        "Structured generation failed for %s "
                        "(attempt %d of 2).",
                        document.filename,
                        attempt + 1
                    )

                else:
                    raise

        raise ExtractionError(
            "Model output remained invalid after two attempts."
        )
