from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from app.api.v1.jobs import run_language_detection_for_s3_key
from app.schemas.language import LanguageDetectionResult
from app.services.audio import (
    CorruptedMediaError,
    MediaNotFoundError,
    NoAudioStreamError,
    UnsupportedMediaFormatError,
    extract_audio_to_wav,
    get_wav_duration,
    resolve_ffmpeg_binary,
    slice_audio_windows,
    write_wav_mono_int16,
)
from app.services.language import (
    LanguageDetector,
    RawWindowInference,
    segment_window_predictions,
)
from app.services.language_models import (
    UNKNOWN_LANGUAGE,
    BaseLanguageModel,
    LanguagePrediction,
    available_language_models,
    create_language_model,
    normalize_language_name,
    register_language_model,
)


def _generate_sine_wav(
    path: Path,
    *,
    duration_s: float = 6.0,
    sample_rate: int = 16_000,
    channels: int = 1,
    amplitude: float = 0.25,
    freq_hz: float = 440.0,
) -> Path:
    t = np.linspace(0.0, duration_s, int(round(duration_s * sample_rate)), endpoint=False)
    mono = (amplitude * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    pcm = (np.clip(mono, -1.0, 1.0) * 32767.0).astype(np.int16)
    if channels > 1:
        pcm = np.repeat(pcm[:, None], channels, axis=1).reshape(-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


class MockSequenceLanguageModel(BaseLanguageModel):
    """Deterministic mocked BaseLanguageModel returning scripted predictions per call."""

    def __init__(self, scripted: list[LanguagePrediction]) -> None:
        self._scripted = list(scripted)
        self._idx = 0
        self._loaded = False
        self.calls: list[str] = []

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def supported_languages(self) -> list[str]:
        return ["Telugu", "Hindi", "Tamil", "Kannada", "Malayalam", "English"]

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "name": "mock-lid",
            "model_id": "mock/lid-v1",
            "runtime": "mock",
            "device": "cpu",
            "supported_languages": self.supported_languages,
        }

    def load(self) -> None:
        self._loaded = True

    def predict(self, audio_path: str) -> LanguagePrediction:
        if not self._loaded:
            raise RuntimeError("Model must be loaded before predict()")
        self.calls.append(audio_path)
        pred = self._scripted[min(self._idx, len(self._scripted) - 1)]
        self._idx += 1
        return pred


def test_language_normalization() -> None:
    assert normalize_language_name("te") == "Telugu"
    assert normalize_language_name("telugu") == "Telugu"
    assert normalize_language_name("HI") == "Hindi"
    assert normalize_language_name("ta") == "Tamil"
    assert normalize_language_name("kn") == "Kannada"
    assert normalize_language_name("ml") == "Malayalam"
    assert normalize_language_name("en") == "English"
    assert normalize_language_name("unknown") == UNKNOWN_LANGUAGE


def test_model_factory_and_registration() -> None:
    backends = available_language_models()
    assert "anuvani" in backends
    assert "whisper" in backends

    anuvani = create_language_model("anuvani")
    assert anuvani.metadata["name"] == "anuvani-lid"
    assert anuvani.is_loaded is False

    whisper = create_language_model("whisper", model_size="tiny")
    assert whisper.metadata["model_id"] == "openai-whisper/tiny"

    register_language_model(
        "mock-test",
        lambda: MockSequenceLanguageModel([LanguagePrediction(language="Telugu", confidence=0.95)]),
    )
    custom = create_language_model("mock-test")
    assert isinstance(custom, BaseLanguageModel)

    with pytest.raises(ValueError, match="Unknown language model backend"):
        create_language_model("nonexistent-backend")


def test_audio_extraction_normalizes_stereo_44k_to_16k_mono(tmp_path: Path) -> None:
    src = _generate_sine_wav(
        tmp_path / "stereo_44k.wav",
        duration_s=2.0,
        sample_rate=44_100,
        channels=2,
    )
    out = extract_audio_to_wav(src, tmp_path / "normalized.wav")
    assert out.is_file()
    with wave.open(str(out), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16_000
        assert wf.getsampwidth() == 2
    assert math.isclose(get_wav_duration(out), 2.0, abs_tol=0.05)


def test_audio_extraction_error_handling(tmp_path: Path) -> None:
    with pytest.raises(MediaNotFoundError):
        extract_audio_to_wav(tmp_path / "missing.mp4", tmp_path / "out.wav")

    empty_file = tmp_path / "empty.mp4"
    empty_file.write_bytes(b"")
    with pytest.raises(CorruptedMediaError):
        extract_audio_to_wav(empty_file, tmp_path / "out.wav")

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not audio", encoding="utf-8")
    with pytest.raises(UnsupportedMediaFormatError):
        extract_audio_to_wav(bad_ext, tmp_path / "out.wav")

    corrupt_mp4 = tmp_path / "corrupt.mp4"
    corrupt_mp4.write_bytes(b"not a real mp4 header 1234567890")
    with pytest.raises(CorruptedMediaError):
        extract_audio_to_wav(corrupt_mp4, tmp_path / "out.wav")


def test_audio_extraction_no_audio_stream_video(tmp_path: Path) -> None:
    ffmpeg_bin = resolve_ffmpeg_binary()
    silent_video = tmp_path / "video_only.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:d=1",
            "-an",
            str(silent_video),
        ],
        check=True,
        capture_output=True,
    )
    with pytest.raises(NoAudioStreamError):
        extract_audio_to_wav(silent_video, tmp_path / "out.wav")


def test_audio_windowing_overlap_and_silence(tmp_path: Path) -> None:
    # 11s audio: 5s active, 3s silence, 3s active
    sr = 16_000
    active_5 = np.full(5 * sr, 0.1, dtype=np.float32)
    silent_3 = np.zeros(3 * sr, dtype=np.float32)
    active_3 = np.full(3 * sr, 0.1, dtype=np.float32)
    wav_path = write_wav_mono_int16(tmp_path / "test.wav", np.concatenate([active_5, silent_3, active_3]), sr)

    windows = slice_audio_windows(
        wav_path,
        tmp_path / "windows",
        window_seconds=5.0,
        overlap_seconds=2.0,
        min_tail_seconds=1.0,
    )
    # 0..5, 3..8, 6..11 -> 3 overlapping windows
    assert [(w.start, w.end) for w in windows] == [(0.0, 5.0), (3.0, 8.0), (6.0, 11.0)]
    assert all(w.audio_path.is_file() for w in windows)
    assert windows[0].is_silent is False

    # Pure silence detection
    all_silent = write_wav_mono_int16(tmp_path / "silent.wav", np.zeros(5 * sr, dtype=np.float32), sr)
    silent_wins = slice_audio_windows(all_silent, tmp_path / "silent_wins")
    assert len(silent_wins) == 1
    assert silent_wins[0].is_silent is True

    with pytest.raises(ValueError):
        slice_audio_windows(wav_path, tmp_path / "bad", window_seconds=5.0, overlap_seconds=5.0)


def test_segmentation_smoothing_and_code_switching() -> None:
    def _pred(lang: str, conf: float, alt_lang: str, alt_conf: float) -> LanguagePrediction:
        return LanguagePrediction(
            language=lang,
            confidence=conf,
            probabilities={lang: conf, alt_lang: alt_conf},
        )

    # Telugu -> single low-confidence glitch -> Telugu -> Hindi transition
    raw = [
        RawWindowInference(0.0, 5.0, _pred("Telugu", 0.96, "Hindi", 0.02)),
        RawWindowInference(3.0, 8.0, _pred("Tamil", 0.56, "Telugu", 0.42)),  # transient glitch
        RawWindowInference(6.0, 11.0, _pred("Telugu", 0.95, "Hindi", 0.03)),
        RawWindowInference(9.0, 14.0, _pred("Hindi", 0.88, "Telugu", 0.10)),
        RawWindowInference(12.0, 17.0, _pred("Hindi", 0.94, "Telugu", 0.04)),
    ]

    segments, smoothed = segment_window_predictions(
        raw,
        video_duration=17.0,
        confidence_threshold=0.55,
        smoothing_window=3,
        min_segment_duration=2.0,
    )
    assert len(smoothed) == 5
    # Transient Tamil spike is smoothed away into Telugu; transition splits cleanly around overlap.
    assert [s.language for s in segments] == ["Telugu", "Hindi"]
    assert segments[0].start == 0.0
    assert segments[0].end == segments[1].start
    assert segments[1].end == 17.0


def test_segmentation_uncertain_and_silence_states() -> None:
    raw = [
        RawWindowInference(
            0.0,
            5.0,
            LanguagePrediction(
                language="Kannada",
                confidence=0.38,
                probabilities={"Kannada": 0.38, "Telugu": 0.35, "Tamil": 0.27},
            ),
        ),
        RawWindowInference(3.0, 8.0, None, is_silent=True),
    ]
    segments, _ = segment_window_predictions(
        raw,
        video_duration=8.0,
        confidence_threshold=0.55,
        smoothing_window=3,
        min_segment_duration=2.0,
    )
    assert len(segments) == 1
    assert segments[0].language == UNKNOWN_LANGUAGE
    assert segments[0].is_uncertain is True


def test_end_to_end_detector_with_mp4_and_mocked_model(tmp_path: Path) -> None:
    ffmpeg_bin = resolve_ffmpeg_binary()
    wav_src = _generate_sine_wav(tmp_path / "audio.wav", duration_s=11.0, sample_rate=16_000)
    mp4_path = tmp_path / "cooking_clip.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=160x120:d=11",
            "-i",
            str(wav_src),
            "-shortest",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            str(mp4_path),
        ],
        check=True,
        capture_output=True,
    )

    mock_model = MockSequenceLanguageModel(
        [
            LanguagePrediction("Telugu", 0.96, probabilities={"Telugu": 0.96, "Hindi": 0.04}),
            LanguagePrediction("Telugu", 0.92, probabilities={"Telugu": 0.92, "Hindi": 0.08}),
            LanguagePrediction("Hindi", 0.93, probabilities={"Hindi": 0.93, "Telugu": 0.07}),
        ]
    )

    detector = LanguageDetector(
        model=mock_model,
        window_seconds=5.0,
        overlap_seconds=2.0,
        confidence_threshold=0.55,
        smoothing_window=3,
        min_segment_duration=2.0,
    )
    result = detector.detect_segments(mp4_path)

    assert isinstance(result, LanguageDetectionResult)
    assert mock_model.is_loaded is True
    assert len(mock_model.calls) == 3
    assert result.video_duration >= 10.5
    assert result.dominant_language == "Telugu"
    assert set(result.languages_detected) == {"Telugu", "Hindi"}
    assert result.has_code_switching is True
    assert result.model_metadata.name == "mock-lid"
    assert result.model_metadata.boundary_granularity == "window-level"
    assert sum(result.language_shares.values()) == pytest.approx(1.0, abs=0.01)


def test_job_integration_helper_without_aws_credentials(tmp_path: Path) -> None:
    wav_src = _generate_sine_wav(tmp_path / "source.wav", duration_s=4.0)
    mock_model = MockSequenceLanguageModel(
        [LanguagePrediction("Malayalam", 0.94, probabilities={"Malayalam": 0.94, "Tamil": 0.06})]
    )
    detector = LanguageDetector(model=mock_model)

    def _fake_download(s3_key: str, destination_path: str | Path) -> Path:
        dst = Path(destination_path)
        dst.write_bytes(wav_src.read_bytes())
        return dst

    with (
        patch("app.api.v1.jobs.download_s3_object", side_effect=_fake_download),
        patch("app.api.v1.jobs.get_language_detector", return_value=detector),
    ):
        payload = run_language_detection_for_s3_key("uploads/job-123/source.wav")

    assert payload["dominant_language"] == "Malayalam"
    assert payload["languages_detected"] == ["Malayalam"]
    assert len(payload["segments"]) == 1
