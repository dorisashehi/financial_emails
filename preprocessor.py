
import logging
import re
import unicodedata

from pathlib import Path
from dataclasses import dataclass


logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Represents an input financial document."""

    filename: str
    original_text: str
    cleaned_text: str
    error: str | None = None


def clean_text(text: str) -> str:
    """Normalize text while preserving financial information."""

    text = unicodedata.normalize("NFC", text)

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Replace non-breaking spaces
    text = text.replace("\u00a0", " ")

    # Remove unnecessary spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Remove unnecessary empty lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def read_document(file_path: Path) -> Document:
    """Read and preprocess a single text document."""

    try:
        original_text = file_path.read_text(
            encoding="utf-8-sig"
        )

        cleaned_text = clean_text(original_text)

        if not cleaned_text:
            raise ValueError("Document is empty.")

        return Document(
            filename=file_path.name,
            original_text=original_text,
            cleaned_text=cleaned_text
        )

    except (OSError, UnicodeError, ValueError) as error:

        logger.warning(
            "Unable to process document: %s",
            file_path.name
        )

        return Document(
            filename=file_path.name,
            original_text="",
            cleaned_text="",
            error=str(error)
        )


def load_documents(input_folder: str | Path) -> list[Document]:
    """Load all text documents from an input folder."""

    folder = Path(input_folder)

    if not folder.exists():
        raise FileNotFoundError(
            f"Input folder does not exist: {folder}"
        )

    if not folder.is_dir():
        raise NotADirectoryError(
            f"Input path is not a directory: {folder}"
        )

    files = sorted(
        file for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() == ".txt"
    )

    return [read_document(file) for file in files]
