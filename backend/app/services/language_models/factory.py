from __future__ import annotations

from collections.abc import Callable
from typing import Any

from app.core.config import Settings, get_settings
from app.services.language_models.anuvani import AnuvaniLanguageModel
from app.services.language_models.base import BaseLanguageModel
from app.services.language_models.whisper import WhisperLanguageModel

ModelBuilder = Callable[..., BaseLanguageModel]

_MODEL_REGISTRY: dict[str, ModelBuilder] = {
    "anuvani": AnuvaniLanguageModel,
    "anuvani-lid": AnuvaniLanguageModel,
    "whisper": WhisperLanguageModel,
}


def register_language_model(name: str, builder: ModelBuilder) -> None:
    """Register a custom BaseLanguageModel builder under a backend name."""
    _MODEL_REGISTRY[name.strip().lower()] = builder


def available_language_models() -> list[str]:
    """Return registered language model backend names."""
    return sorted(_MODEL_REGISTRY.keys())


def create_language_model(
    backend: str | None = None,
    *,
    settings: Settings | None = None,
    **overrides: Any,
) -> BaseLanguageModel:
    """Instantiate a configured BaseLanguageModel without loading weights yet."""
    cfg = settings or get_settings()
    selected = (backend or cfg.language_model_backend).strip().lower()

    if selected in ("anuvani", "anuvani-lid"):
        params: dict[str, Any] = {
            "model_id": cfg.language_anuvani_model_id,
            "runtime": cfg.language_anuvani_runtime,
            "device": cfg.language_device,
        }
        params.update({k: v for k, v in overrides.items() if v is not None})
        return AnuvaniLanguageModel(**params)

    if selected == "whisper":
        params = {
            "model_size": cfg.language_whisper_model_size,
            "device": cfg.language_device,
        }
        params.update({k: v for k, v in overrides.items() if v is not None})
        return WhisperLanguageModel(**params)

    if selected in _MODEL_REGISTRY:
        return _MODEL_REGISTRY[selected](**overrides)

    raise ValueError(
        f"Unknown language model backend '{selected}'. "
        f"Available backends: {available_language_models()}"
    )
