from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal

import numpy as np

from app.services.audio import load_audio_16k_mono
from app.services.language_models.base import (
    BaseLanguageModel,
    LanguagePrediction,
    language_name_to_code,
    normalize_language_name,
    resolve_device,
)

logger = logging.getLogger(__name__)

ANUVANI_DEFAULT_LABELS: list[str] = [
    "assamese",
    "bengali",
    "bodo",
    "dogri",
    "english",
    "gujarati",
    "hindi",
    "kannada",
    "kashmiri",
    "konkani",
    "maithili",
    "malayalam",
    "manipuri",
    "marathi",
    "nepali",
    "odia",
    "punjabi",
    "sanskrit",
    "santali",
    "sindhi",
    "tamil",
    "telugu",
    "urdu",
]

AnuvaniRuntime = Literal["onnx_int8", "onnx_fp32", "pytorch"]

_ONNX_FILENAMES: dict[str, str] = {
    "onnx_int8": "mobile_inference/models/anuvani_lid.int8.onnx",
    "onnx_fp32": "triton_inference/assets/model/anuvani_lid.onnx",
}


class AnuvaniLanguageModel(BaseLanguageModel):
    """Adapter for CIIL/Anuvani-LID supporting ONNX Runtime (INT8/FP32) and PyTorch."""

    def __init__(
        self,
        model_id: str = "CIIL/Anuvani-LID",
        *,
        runtime: AnuvaniRuntime = "onnx_int8",
        device: str = "auto",
        local_model_path: str | None = None,
    ) -> None:
        if runtime not in ("onnx_int8", "onnx_fp32", "pytorch"):
            raise ValueError(
                f"Unsupported Anuvani runtime '{runtime}'. "
                "Expected one of: 'onnx_int8', 'onnx_fp32', 'pytorch'."
            )
        self.model_id = model_id
        self.runtime: AnuvaniRuntime = runtime
        self.requested_device = device
        self.device = resolve_device(device)
        self.local_model_path = local_model_path

        self._session: Any = None
        self._model: Any = None
        self._feature_extractor: Any = None
        self._labels: list[str] = list(ANUVANI_DEFAULT_LABELS)

    @property
    def is_loaded(self) -> bool:
        if self.runtime == "pytorch":
            return self._model is not None and self._feature_extractor is not None
        return self._session is not None

    @property
    def supported_languages(self) -> list[str]:
        return [normalize_language_name(lbl) for lbl in self._labels]

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "name": "anuvani-lid",
            "model_id": self.model_id,
            "runtime": self.runtime,
            "device": self.device,
            "supported_languages": self.supported_languages,
        }

    def load(self) -> None:
        if self.is_loaded:
            return
        if self.runtime == "pytorch":
            self._load_pytorch()
        else:
            self._load_onnx()

    def _load_onnx(self) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        onnx_rel = _ONNX_FILENAMES[self.runtime]
        if self.local_model_path and Path(self.local_model_path).is_file():
            model_file = self.local_model_path
        else:
            logger.info("Loading Anuvani-LID (%s) from %s", self.runtime, self.model_id)
            model_file = hf_hub_download(self.model_id, onnx_rel)
            labels_file = hf_hub_download(self.model_id, "labels.txt")
            loaded_labels = Path(labels_file).read_text(encoding="utf-8").split()
            if loaded_labels:
                self._labels = loaded_labels

        providers = ["CPUExecutionProvider"]
        if self.device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self._session = ort.InferenceSession(str(model_file), providers=providers)
        logger.info("Loaded Anuvani-LID ONNX session (%s) with providers=%s", self.runtime, providers)

    def _load_pytorch(self) -> None:
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        source = self.local_model_path or self.model_id
        logger.info("Loading Anuvani-LID PyTorch model from %s on %s", source, self.device)
        self._feature_extractor = AutoFeatureExtractor.from_pretrained(source)
        model = AutoModelForAudioClassification.from_pretrained(source, trust_remote_code=True)
        model.eval()
        model.to(self.device)
        self._model = model
        if getattr(model.config, "id2label", None):
            self._labels = [
                model.config.id2label[str(i)] if str(i) in model.config.id2label else model.config.id2label[i]
                for i in range(len(model.config.id2label))
            ]

    def unload(self) -> None:
        self._session = None
        self._model = None
        self._feature_extractor = None

    def predict(self, audio_path: str) -> LanguagePrediction:
        if not self.is_loaded:
            self.load()

        wav = load_audio_16k_mono(audio_path)
        if wav.size == 0:
            raise ValueError(f"Empty audio waveform in {audio_path}")

        if self.runtime == "pytorch":
            logits = self._infer_pytorch(wav)
        else:
            logits = self._infer_onnx(wav)

        shifted = logits - np.max(logits)
        exp_logits = np.exp(shifted)
        probs = exp_logits / np.sum(exp_logits)

        prob_map: dict[str, float] = {}
        for idx, raw_lbl in enumerate(self._labels):
            canonical = normalize_language_name(raw_lbl)
            prob_map[canonical] = float(probs[idx])

        top_idx = int(np.argmax(probs))
        raw_top = self._labels[top_idx]
        top_lang = normalize_language_name(raw_top)
        return LanguagePrediction(
            language=top_lang,
            language_code=language_name_to_code(top_lang),
            confidence=float(probs[top_idx]),
            probabilities=prob_map,
            raw_label=raw_top,
        )

    def _infer_onnx(self, wav: np.ndarray) -> np.ndarray:
        inputs = {
            "audio": wav[None, :].astype(np.float32, copy=False),
            "audio_length": np.array([len(wav)], dtype=np.int64),
        }
        logits = self._session.run(["logits"], inputs)[0][0]
        return np.asarray(logits, dtype=np.float64)

    def _infer_pytorch(self, wav: np.ndarray) -> np.ndarray:
        import torch

        inputs = self._feature_extractor(wav, sampling_rate=16_000, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self._model(**inputs).logits[0].detach().cpu().numpy()
        return np.asarray(logits, dtype=np.float64)
