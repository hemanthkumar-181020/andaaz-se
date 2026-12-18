from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import Settings, get_settings
from app.schemas.language import (
    LanguageCandidate,
    LanguageDetectionResult,
    LanguageSegment,
    ModelMetadata,
    WindowPrediction,
)
from app.services.audio import (
    extract_audio_to_wav,
    get_wav_duration,
    slice_audio_windows,
)
from app.services.language_models.base import (
    UNKNOWN_LANGUAGE,
    UNKNOWN_LANGUAGE_CODE,
    BaseLanguageModel,
    LanguagePrediction,
    language_name_to_code,
    normalize_language_name,
)
from app.services.language_models.factory import create_language_model

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RawWindowInference:
    """Raw model inference output paired with its audio window span."""

    start: float
    end: float
    prediction: LanguagePrediction | None
    is_silent: bool = False


def _smooth_window_predictions(
    raw_windows: list[RawWindowInference],
    *,
    confidence_threshold: float,
    smoothing_window: int,
) -> list[WindowPrediction]:
    """Smooth overlapping window probability distributions and apply confidence thresholding."""
    n = len(raw_windows)
    if n == 0:
        return []

    half = max(0, smoothing_window // 2)
    smoothed: list[WindowPrediction] = []

    for idx, item in enumerate(raw_windows):
        if item.is_silent or item.prediction is None:
            smoothed.append(
                WindowPrediction(
                    start=item.start,
                    end=item.end,
                    language=UNKNOWN_LANGUAGE,
                    language_code=UNKNOWN_LANGUAGE_CODE,
                    confidence=0.0,
                    is_uncertain=True,
                    is_silent=True,
                    top_candidates=[],
                )
            )
            continue

        agg_probs: dict[str, float] = {}
        total_weight = 0.0
        lo = max(0, idx - half)
        hi = min(n - 1, idx + half)
        own_conf = float(item.prediction.confidence)
        # Keep genuine high-confidence code-switches sharp; lean on neighbors when borderline.
        center_multiplier = 4.0 if own_conf >= 0.75 else 2.0

        for j in range(lo, hi + 1):
            neighbor = raw_windows[j]
            if neighbor.is_silent or neighbor.prediction is None:
                continue
            dist = abs(j - idx)
            weight = center_multiplier if dist == 0 else float(half + 1 - dist)
            total_weight += weight
            probs = neighbor.prediction.probabilities
            if probs:
                for lang, prob in probs.items():
                    canonical = normalize_language_name(lang)
                    agg_probs[canonical] = agg_probs.get(canonical, 0.0) + weight * float(prob)
            else:
                canonical = normalize_language_name(neighbor.prediction.language)
                agg_probs[canonical] = agg_probs.get(canonical, 0.0) + weight * float(
                    neighbor.prediction.confidence
                )

        if total_weight <= 0.0 or not agg_probs:
            smoothed.append(
                WindowPrediction(
                    start=item.start,
                    end=item.end,
                    language=UNKNOWN_LANGUAGE,
                    language_code=UNKNOWN_LANGUAGE_CODE,
                    confidence=0.0,
                    is_uncertain=True,
                    is_silent=False,
                    top_candidates=[],
                )
            )
            continue

        norm_probs = {lang: min(1.0, val / total_weight) for lang, val in agg_probs.items()}
        ranked = sorted(norm_probs.items(), key=lambda kv: kv[1], reverse=True)
        top_lang, top_conf = ranked[0]
        top_conf = round(float(top_conf), 4)

        is_uncertain = top_conf < confidence_threshold or top_lang == UNKNOWN_LANGUAGE
        resolved_lang = UNKNOWN_LANGUAGE if is_uncertain else top_lang
        resolved_code = (
            UNKNOWN_LANGUAGE_CODE if is_uncertain else language_name_to_code(resolved_lang)
        )

        candidates = [
            LanguageCandidate(
                language=lang,
                language_code=language_name_to_code(lang),
                confidence=round(float(prob), 4),
            )
            for lang, prob in ranked[:3]
        ]

        smoothed.append(
            WindowPrediction(
                start=item.start,
                end=item.end,
                language=resolved_lang,
                language_code=resolved_code,
                confidence=top_conf,
                is_uncertain=is_uncertain,
                is_silent=False,
                top_candidates=candidates,
            )
        )

    return smoothed


def _merge_adjacent_segments(segments: list[LanguageSegment]) -> list[LanguageSegment]:
    """Merge adjacent segments that share the same language label."""
    if not segments:
        return []
    merged: list[LanguageSegment] = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        if prev.language == seg.language and prev.is_uncertain == seg.is_uncertain:
            prev_dur = max(1e-6, prev.end - prev.start)
            seg_dur = max(1e-6, seg.end - seg.start)
            weighted_conf = (prev.confidence * prev_dur + seg.confidence * seg_dur) / (
                prev_dur + seg_dur
            )
            merged[-1] = LanguageSegment(
                start=prev.start,
                end=seg.end,
                language=prev.language,
                confidence=round(weighted_conf, 4),
                language_code=prev.language_code,
                is_uncertain=prev.is_uncertain,
                window_count=prev.window_count + seg.window_count,
            )
        else:
            merged.append(seg)
    return merged


def _suppress_short_blips(
    segments: list[LanguageSegment],
    *,
    min_segment_duration: float,
) -> list[LanguageSegment]:
    """Absorb brief interior instability blips surrounded by the same language."""
    if len(segments) < 3 or min_segment_duration <= 0.0:
        return segments

    result = list(segments)
    changed = True
    while changed and len(result) >= 3:
        changed = False
        for i in range(1, len(result) - 1):
            cur = result[i]
            prev = result[i - 1]
            nxt = result[i + 1]
            dur = cur.end - cur.start
            if (
                (dur < min_segment_duration or cur.window_count == 1)
                and prev.language == nxt.language
                and prev.is_uncertain == nxt.is_uncertain
                and not prev.is_uncertain
            ):
                # Re-label short interior glitch to the surrounding language and merge.
                result[i] = LanguageSegment(
                    start=cur.start,
                    end=cur.end,
                    language=prev.language,
                    confidence=prev.confidence,
                    language_code=prev.language_code,
                    is_uncertain=False,
                    window_count=cur.window_count,
                )
                result = _merge_adjacent_segments(result)
                changed = True
                break
    return result


def segment_window_predictions(
    raw_windows: list[RawWindowInference],
    *,
    video_duration: float,
    confidence_threshold: float = 0.55,
    smoothing_window: int = 3,
    min_segment_duration: float = 2.0,
) -> tuple[list[LanguageSegment], list[WindowPrediction]]:
    """Aggregate overlapping window predictions into contiguous timestamped segments."""
    smoothed = _smooth_window_predictions(
        raw_windows,
        confidence_threshold=confidence_threshold,
        smoothing_window=smoothing_window,
    )
    if not smoothed:
        return [], []

    groups: list[list[WindowPrediction]] = [[smoothed[0]]]
    for wp in smoothed[1:]:
        if wp.language == groups[-1][-1].language and wp.is_uncertain == groups[-1][-1].is_uncertain:
            groups[-1].append(wp)
        else:
            groups.append([wp])

    # Convert consecutive groups into non-overlapping segments by splitting overlaps at midpoint.
    raw_segments: list[LanguageSegment] = []
    for idx, grp in enumerate(groups):
        seg_start = grp[0].start if idx == 0 else raw_segments[-1].end
        seg_end = grp[-1].end
        if idx < len(groups) - 1:
            next_start = groups[idx + 1][0].start
            seg_end = round((next_start + seg_end) / 2.0, 3)
        elif video_duration > 0.0:
            seg_end = round(min(video_duration, max(seg_end, video_duration)), 3)

        seg_end = max(seg_start, seg_end)
        avg_conf = sum(w.confidence for w in grp) / len(grp)
        raw_segments.append(
            LanguageSegment(
                start=round(seg_start, 3),
                end=round(seg_end, 3),
                language=grp[0].language,
                confidence=round(avg_conf, 4),
                language_code=grp[0].language_code,
                is_uncertain=grp[0].is_uncertain,
                window_count=len(grp),
            )
        )

    merged = _merge_adjacent_segments(raw_segments)
    cleaned = _suppress_short_blips(merged, min_segment_duration=min_segment_duration)
    return cleaned, smoothed


def _summarize_segments(
    segments: list[LanguageSegment],
) -> tuple[str, list[str], dict[str, float]]:
    """Compute dominant language, ordered detected languages, and duration shares."""
    durations: dict[str, float] = {}
    for seg in segments:
        if seg.is_uncertain or seg.language == UNKNOWN_LANGUAGE:
            continue
        dur = max(0.0, seg.end - seg.start)
        durations[seg.language] = durations.get(seg.language, 0.0) + dur

    if not durations:
        return UNKNOWN_LANGUAGE, [], {}

    ordered = sorted(durations.items(), key=lambda kv: kv[1], reverse=True)
    total_known = sum(durations.values())
    dominant = ordered[0][0]
    languages_detected = [lang for lang, _ in ordered]
    shares = {
        lang: round(dur / total_known, 4) if total_known > 0 else 0.0 for lang, dur in ordered
    }
    return dominant, languages_detected, shares


class LanguageDetector:
    """High-level Indian spoken-language detection pipeline for cooking videos."""

    def __init__(
        self,
        model: BaseLanguageModel | None = None,
        *,
        backend: str | None = None,
        settings: Settings | None = None,
        window_seconds: float | None = None,
        overlap_seconds: float | None = None,
        min_tail_seconds: float | None = None,
        confidence_threshold: float | None = None,
        smoothing_window: int | None = None,
        min_segment_duration: float | None = None,
        silence_rms_threshold: float | None = None,
        ffmpeg_path: str | None = None,
        **model_overrides: Any,
    ) -> None:
        self.settings = settings or get_settings()
        self.model = model or create_language_model(
            backend=backend,
            settings=self.settings,
            **model_overrides,
        )
        self.window_seconds = (
            window_seconds if window_seconds is not None else self.settings.language_window_seconds
        )
        self.overlap_seconds = (
            overlap_seconds
            if overlap_seconds is not None
            else self.settings.language_overlap_seconds
        )
        self.min_tail_seconds = (
            min_tail_seconds
            if min_tail_seconds is not None
            else self.settings.language_min_tail_seconds
        )
        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else self.settings.language_confidence_threshold
        )
        self.smoothing_window = (
            smoothing_window
            if smoothing_window is not None
            else self.settings.language_smoothing_window
        )
        self.min_segment_duration = (
            min_segment_duration
            if min_segment_duration is not None
            else self.settings.language_min_segment_duration
        )
        self.silence_rms_threshold = (
            silence_rms_threshold
            if silence_rms_threshold is not None
            else self.settings.language_silence_rms_threshold
        )
        self.ffmpeg_path = ffmpeg_path if ffmpeg_path is not None else self.settings.language_ffmpeg_path

    def load(self) -> None:
        """Eagerly load the underlying language detection model."""
        self.model.load()

    def detect_segments(self, media_path: str | Path) -> LanguageDetectionResult:
        """Extract normalized audio, run windowed inference, and return timestamped segments."""
        src_path = Path(media_path)

        with tempfile.TemporaryDirectory(prefix="andaaz_lid_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            normalized_wav = extract_audio_to_wav(
                src_path,
                tmp_root / "normalized.wav",
                ffmpeg_path=self.ffmpeg_path,
            )
            duration = round(get_wav_duration(normalized_wav), 3)
            windows = slice_audio_windows(
                normalized_wav,
                tmp_root / "windows",
                window_seconds=self.window_seconds,
                overlap_seconds=self.overlap_seconds,
                min_tail_seconds=self.min_tail_seconds,
                silence_rms_threshold=self.silence_rms_threshold,
            )
            self.model.load()

            raw_results: list[RawWindowInference] = []
            for win in windows:
                if win.is_silent:
                    raw_results.append(
                        RawWindowInference(
                            start=win.start,
                            end=win.end,
                            prediction=None,
                            is_silent=True,
                        )
                    )
                    continue
                pred = self.model.predict(str(win.audio_path))
                raw_results.append(
                    RawWindowInference(
                        start=win.start,
                        end=win.end,
                        prediction=pred,
                        is_silent=False,
                    )
                )

        segments, smoothed_windows = segment_window_predictions(
            raw_results,
            video_duration=duration,
            confidence_threshold=self.confidence_threshold,
            smoothing_window=self.smoothing_window,
            min_segment_duration=self.min_segment_duration,
        )
        dominant, detected, shares = _summarize_segments(segments)

        meta_dict = self.model.metadata
        model_metadata = ModelMetadata(
            name=str(meta_dict.get("name", self.model.__class__.__name__)),
            model_id=str(meta_dict.get("model_id", "")),
            runtime=str(meta_dict.get("runtime", "unknown")),
            device=str(meta_dict.get("device", "cpu")),
            supported_languages=list(meta_dict.get("supported_languages", [])),
            window_seconds=self.window_seconds,
            overlap_seconds=self.overlap_seconds,
            confidence_threshold=self.confidence_threshold,
        )

        return LanguageDetectionResult(
            video_duration=duration,
            dominant_language=dominant,
            languages_detected=detected,
            language_shares=shares,
            has_code_switching=len(detected) > 1,
            segments=segments,
            window_predictions=smoothed_windows,
            model_metadata=model_metadata,
        )


@lru_cache(maxsize=1)
def get_language_detector() -> LanguageDetector:
    """Return a shared cached LanguageDetector instance to avoid duplicate model loads."""
    return LanguageDetector()


def detect_languages(media_path: str | Path) -> LanguageDetectionResult:
    """Convenience function to detect spoken-language segments using the shared detector."""
    return get_language_detector().detect_segments(media_path)
