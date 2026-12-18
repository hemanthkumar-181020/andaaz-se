from __future__ import annotations

import logging
from typing import Any

from app.services.audio import load_audio_16k_mono
from app.services.language_models.base import (
    BaseLanguageModel,
    LanguagePrediction,
    language_name_to_code,
    normalize_language_name,
    resolve_device,
)

logger = logging.getLogger(__name__)


class WhisperLanguageModel(BaseLanguageModel):
    """Baseline spoken-language identification adapter using OpenAI Whisper."""

    def __init__(
        self,
        model_size: str = "base",
        *,
        device: str = "auto",
    ) -> None:
        self.model_size = model_size
        self.device = resolve_device(device)
        self._model: Any = None
        self._supported: list[str] = []

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def supported_languages(self) -> list[str]:
        if self._supported:
            return self._supported
        try:
            from whisper.tokenizer import LANGUAGES

            return [normalize_language_name(code) for code in LANGUAGES]
        except ImportError:
            return []

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "name": "whisper",
            "model_id": f"openai-whisper/{self.model_size}",
            "runtime": "pytorch",
            "device": self.device,
            "supported_languages": self.supported_languages,
        }

    def load(self) -> None:
        if self.is_loaded:
            return
        import whisper
        from whisper.tokenizer import LANGUAGES

        logger.info("Loading OpenAI Whisper '%s' on %s", self.model_size, self.device)
        self._model = whisper.load_model(self.model_size, device=self.device)
        self._supported = [normalize_language_name(code) for code in LANGUAGES]

    def unload(self) -> None:
        self._model = None

    def predict(self, audio_path: str) -> LanguagePrediction:
        if not self.is_loaded:
            self.load()

        import whisper

        wav = load_audio_16k_mono(audio_path)
        if wav.size == 0:
            raise ValueError(f"Empty audio waveform in {audio_path}")

        padded = whisper.pad_or_trim(wav)
        mel = whisper.log_mel_spectrogram(padded, n_mels=self._model.dims.n_mels).to(
            self._model.device
        )
        _, raw_probs = self._model.detect_language(mel)

        prob_map: dict[str, float] = {}
        for code, prob in raw_probs.items():
            canonical = normalize_language_name(code)
            prob_map[canonical] = max(prob_map.get(canonical, 0.0), float(prob))

        top_code = max(raw_probs, key=raw_probs.get)
        top_lang = normalize_language_name(top_code)
        return LanguagePrediction(
            language=top_lang,
            language_code=language_name_to_code(top_lang),
            confidence=float(raw_probs[top_code]),
            probabilities=prob_map,
            raw_label=top_code,
        )
