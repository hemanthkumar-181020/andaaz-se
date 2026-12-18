from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

# All 22 scheduled Indian languages + English mapped to canonical display names and ISO codes.
LANGUAGE_CODE_TO_NAME: dict[str, str] = {
    "as": "Assamese",
    "bn": "Bengali",
    "brx": "Bodo",
    "doi": "Dogri",
    "en": "English",
    "gu": "Gujarati",
    "hi": "Hindi",
    "kn": "Kannada",
    "ks": "Kashmiri",
    "kok": "Konkani",
    "mai": "Maithili",
    "ml": "Malayalam",
    "mni": "Manipuri",
    "mr": "Marathi",
    "ne": "Nepali",
    "or": "Odia",
    "ory": "Odia",
    "pa": "Punjabi",
    "sa": "Sanskrit",
    "sat": "Santali",
    "sd": "Sindhi",
    "ta": "Tamil",
    "te": "Telugu",
    "ur": "Urdu",
}

LANGUAGE_NAME_TO_CODE: dict[str, str] = {
    "assamese": "as",
    "bengali": "bn",
    "bodo": "brx",
    "dogri": "doi",
    "english": "en",
    "gujarati": "gu",
    "hindi": "hi",
    "kannada": "kn",
    "kashmiri": "ks",
    "konkani": "kok",
    "maithili": "mai",
    "malayalam": "ml",
    "manipuri": "mni",
    "marathi": "mr",
    "nepali": "ne",
    "odia": "or",
    "oriya": "or",
    "punjabi": "pa",
    "panjabi": "pa",
    "sanskrit": "sa",
    "santali": "sat",
    "sindhi": "sd",
    "tamil": "ta",
    "telugu": "te",
    "urdu": "ur",
}

UNKNOWN_LANGUAGE = "unknown"
UNKNOWN_LANGUAGE_CODE = "unk"


def normalize_language_name(raw_label: str) -> str:
    """Normalize an ISO code or raw model label to a canonical display language name."""
    cleaned = raw_label.strip().lower()
    if cleaned in ("unknown", "unk", "silence", "silent", ""):
        return UNKNOWN_LANGUAGE
    if cleaned in LANGUAGE_CODE_TO_NAME:
        return LANGUAGE_CODE_TO_NAME[cleaned]
    if cleaned in LANGUAGE_NAME_TO_CODE:
        code = LANGUAGE_NAME_TO_CODE[cleaned]
        return LANGUAGE_CODE_TO_NAME[code]
    return raw_label.strip().title()


def language_name_to_code(language_name: str) -> str:
    """Resolve a canonical language name to its ISO code, or return a fallback code."""
    cleaned = language_name.strip().lower()
    if cleaned in ("unknown", "unk", ""):
        return UNKNOWN_LANGUAGE_CODE
    if cleaned in LANGUAGE_NAME_TO_CODE:
        return LANGUAGE_NAME_TO_CODE[cleaned]
    if cleaned in LANGUAGE_CODE_TO_NAME:
        return cleaned
    return cleaned[:3]


def resolve_device(requested: str = "auto") -> str:
    """Resolve 'auto' device selection to 'cuda' if available, else 'cpu'."""
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


@dataclass(frozen=True)
class LanguagePrediction:
    """Normalized prediction returned by any BaseLanguageModel adapter."""

    language: str
    confidence: float
    language_code: str = ""
    probabilities: dict[str, float] = field(default_factory=dict)
    raw_label: str | None = None

    def __post_init__(self) -> None:
        if not self.language_code:
            object.__setattr__(self, "language_code", language_name_to_code(self.language))


class BaseLanguageModel(ABC):
    """Abstract interface for spoken-language identification model adapters."""

    @abstractmethod
    def load(self) -> None:
        """Load model weights and preprocessors into memory."""

    @abstractmethod
    def predict(self, audio_path: str) -> LanguagePrediction:
        """Predict spoken language and confidence scores for a single audio clip."""

    @property
    def is_loaded(self) -> bool:
        """Return True when the model is loaded and ready for inference."""
        return False

    def unload(self) -> None:
        """Release model resources from memory if supported."""

    @property
    def supported_languages(self) -> list[str]:
        """Return canonical names of languages supported by this adapter."""
        return []

    @property
    def metadata(self) -> dict[str, Any]:
        """Return adapter metadata for diagnostics and structured results."""
        return {
            "name": self.__class__.__name__,
            "model_id": "",
            "runtime": "unknown",
            "device": "cpu",
            "supported_languages": self.supported_languages,
        }
