"""Benchmark spoken-language identification models on identical audio samples.

Usage:
    python scripts/benchmark_language.py --mode samples --models anuvani:onnx_int8 anuvani:pytorch whisper:base
    python scripts/benchmark_language.py --mode manifest --manifest path/to/manifest.json --models anuvani:onnx_int8 whisper:base

Manifest JSON format for cooking videos or multi-segment evaluation:
[
  {
    "id": "cooking_01",
    "media_path": "data/cooking_01.mp4",
    "segments": [
      {"start": 0.0, "end": 15.0, "language": "Telugu"},
      {"start": 15.0, "end": 30.0, "language": "Hindi"}
    ]
  }
]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.audio import resolve_ffmpeg_binary, write_wav_mono_int16  # noqa: E402
from app.services.language import LanguageDetector  # noqa: E402
from app.services.language_models import (  # noqa: E402
    create_language_model,
    normalize_language_name,
)


@dataclass(frozen=True)
class GroundTruthSegment:
    start: float
    end: float
    language: str


@dataclass(frozen=True)
class EvalSample:
    sample_id: str
    media_path: Path
    segments: list[GroundTruthSegment]


def _get_process_rss_mb() -> float | None:
    try:
        import psutil  # type: ignore[import-not-found]

        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except ImportError:
        return None


def _build_builtin_sample_suite(work_dir: Path) -> list[EvalSample]:
    """Download public FLEURS / LibriSpeech clips and synthesize a code-switched MP4."""
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    fleurs_clips = [
        ("fleurs_hi", "samples/hi_in.wav", "Hindi"),
        ("fleurs_te", "samples/te_in.wav", "Telugu"),
        ("fleurs_ta", "samples/ta_in.wav", "Tamil"),
        ("fleurs_bn", "samples/bn_in.wav", "Bengali"),
        ("fleurs_mr", "samples/mr_in.wav", "Marathi"),
    ]
    eval_samples: list[EvalSample] = []
    downloaded_wavs: dict[str, tuple[np.ndarray, int]] = {}

    for sample_id, rel_path, lang in fleurs_clips:
        local = Path(hf_hub_download("CIIL/Anuvani-LID", rel_path))
        wav, sr = sf.read(str(local), dtype="float32")
        dur = len(wav) / float(sr)
        downloaded_wavs[lang] = (wav, sr)
        eval_samples.append(
            EvalSample(
                sample_id=sample_id,
                media_path=local,
                segments=[GroundTruthSegment(0.0, round(dur, 3), lang)],
            )
        )

    # Fetch one English LibriSpeech validation clip if reachable
    try:
        import requests

        resp = requests.get(
            "https://datasets-server.huggingface.co/first-rows"
            "?dataset=hf-internal-testing%2Flibrispeech_asr_dummy&config=clean&split=validation",
            timeout=20,
        )
        if resp.status_code == 200:
            rows = resp.json().get("rows", [])
            if rows:
                audio_url = rows[0]["row"]["audio"][0]["src"]
                en_flac = work_dir / "en_sample.flac"
                en_flac.write_bytes(requests.get(audio_url, timeout=20).content)
                wav, sr = sf.read(str(en_flac), dtype="float32")
                dur = len(wav) / float(sr)
                downloaded_wavs["English"] = (wav, sr)
                eval_samples.append(
                    EvalSample(
                        sample_id="librispeech_en",
                        media_path=en_flac,
                        segments=[GroundTruthSegment(0.0, round(dur, 3), "English")],
                    )
                )
    except Exception as exc:
        print(f"[warn] Skipping English sample download: {exc}")

    # Synthesize a multi-language concatenated MP4 video (Telugu -> Hindi -> Tamil)
    if all(lang in downloaded_wavs for lang in ("Telugu", "Hindi", "Tamil")):
        parts: list[np.ndarray] = []
        gt_segs: list[GroundTruthSegment] = []
        cursor = 0.0
        for lang in ("Telugu", "Hindi", "Tamil"):
            wav, sr = downloaded_wavs[lang]
            dur = len(wav) / float(sr)
            parts.append(wav)
            gt_segs.append(GroundTruthSegment(round(cursor, 3), round(cursor + dur, 3), lang))
            cursor += dur

        merged_wav = work_dir / "code_switched.wav"
        write_wav_mono_int16(merged_wav, np.concatenate(parts), sample_rate=16_000)

        ffmpeg_bin = resolve_ffmpeg_binary()
        merged_mp4 = work_dir / "code_switched_cooking_sim.mp4"
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c=black:s=160x120:d={cursor:.2f}",
                "-i",
                str(merged_wav),
                "-shortest",
                "-c:v",
                "mpeg4",
                "-c:a",
                "aac",
                str(merged_mp4),
            ],
            check=True,
            capture_output=True,
        )
        eval_samples.append(
            EvalSample(
                sample_id="synthetic_codeswitch_te_hi_ta",
                media_path=merged_mp4,
                segments=gt_segs,
            )
        )

    return eval_samples


def _load_manifest_suite(manifest_path: Path) -> list[EvalSample]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    samples: list[EvalSample] = []
    for entry in raw:
        media = Path(entry["media_path"])
        if not media.is_absolute():
            media = (base_dir / media).resolve()
        segs = [
            GroundTruthSegment(
                start=float(s["start"]),
                end=float(s["end"]),
                language=normalize_language_name(str(s["language"])),
            )
            for s in entry["segments"]
        ]
        samples.append(EvalSample(sample_id=str(entry["id"]), media_path=media, segments=segs))
    return samples


def _label_at_time(segments: list[Any], timestamp: float) -> str:
    for seg in segments:
        if seg.start <= timestamp < seg.end:
            return seg.language
    return segments[-1].language if segments else "unknown"


def _transition_timestamps(segments: list[Any]) -> list[tuple[float, str, str]]:
    transitions: list[tuple[float, str, str]] = []
    for prev, cur in zip(segments, segments[1:]):
        if prev.language != cur.language:
            transitions.append((cur.start, prev.language, cur.language))
    return transitions


def _evaluate_model_spec(
    spec: str,
    samples: list[EvalSample],
    *,
    window_seconds: float,
    overlap_seconds: float,
    confidence_threshold: float,
    transition_tolerance_s: float = 3.0,
) -> dict[str, Any]:
    if ":" in spec:
        backend, variant = spec.split(":", 1)
    else:
        backend, variant = spec, None

    overrides: dict[str, Any] = {}
    if backend in ("anuvani", "anuvani-lid") and variant:
        overrides["runtime"] = variant
    elif backend == "whisper" and variant:
        overrides["model_size"] = variant

    model = create_language_model(backend=backend, **overrides)
    detector = LanguageDetector(
        model=model,
        window_seconds=window_seconds,
        overlap_seconds=overlap_seconds,
        confidence_threshold=confidence_threshold,
    )

    rss_before = _get_process_rss_mb()
    tracemalloc.start()
    t_load0 = time.perf_counter()
    detector.load()
    load_s = time.perf_counter() - t_load0

    y_true_frames: list[str] = []
    y_pred_frames: list[str] = []
    latencies_ms: list[float] = []
    transition_hits = 0
    transition_total = 0
    per_sample: list[dict[str, Any]] = []

    for sample in samples:
        t0 = time.perf_counter()
        result = detector.detect_segments(sample.media_path)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        # Sample ground-truth vs predicted labels every 1.0s over the clip duration
        total_dur = max(s.end for s in sample.segments)
        t = 0.5
        while t < total_dur:
            y_true_frames.append(_label_at_time(sample.segments, t))
            y_pred_frames.append(_label_at_time(result.segments, t))
            t += 1.0

        # Evaluate language transitions on multi-segment samples
        gt_trans = _transition_timestamps(sample.segments)
        pred_trans = _transition_timestamps(result.segments)
        for gt_time, gt_from, gt_to in gt_trans:
            transition_total += 1
            matched = any(
                abs(p_time - gt_time) <= transition_tolerance_s
                and p_from == gt_from
                and p_to == gt_to
                for p_time, p_from, p_to in pred_trans
            )
            if matched:
                transition_hits += 1

        per_sample.append(
            {
                "sample_id": sample.sample_id,
                "duration_s": result.video_duration,
                "latency_ms": round(elapsed_ms, 1),
                "dominant_language": result.dominant_language,
                "languages_detected": result.languages_detected,
                "segments": [
                    {
                        "start": s.start,
                        "end": s.end,
                        "language": s.language,
                        "confidence": s.confidence,
                    }
                    for s in result.segments
                ],
            }
        )

    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = _get_process_rss_mb()
    model.unload()

    labels = sorted(set(y_true_frames) | set(y_pred_frames))
    acc = float(accuracy_score(y_true_frames, y_pred_frames))
    macro_f1 = float(f1_score(y_true_frames, y_pred_frames, labels=labels, average="macro", zero_division=0))
    cm = confusion_matrix(y_true_frames, y_pred_frames, labels=labels).tolist()
    cls_report = classification_report(
        y_true_frames, y_pred_frames, labels=labels, output_dict=True, zero_division=0
    )

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))

    return {
        "spec": spec,
        "model_metadata": model.metadata,
        "load_seconds": round(load_s, 3),
        "mean_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 1),
        "p95_latency_ms": round(sorted_lat[p95_idx], 1),
        "peak_python_alloc_mb": round(peak_py_bytes / (1024 * 1024), 2),
        "rss_delta_mb": round(rss_after - rss_before, 2)
        if rss_before is not None and rss_after is not None
        else None,
        "frame_accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "transition_accuracy": round(transition_hits / transition_total, 4)
        if transition_total > 0
        else None,
        "transition_hits": transition_hits,
        "transition_total": transition_total,
        "labels": labels,
        "confusion_matrix": cm,
        "per_language": {
            lbl: {
                "precision": round(cls_report[lbl]["precision"], 4),
                "recall": round(cls_report[lbl]["recall"], 4),
                "f1": round(cls_report[lbl]["f1-score"], 4),
                "support_seconds": int(cls_report[lbl]["support"]),
            }
            for lbl in labels
            if lbl in cls_report
        },
        "samples": per_sample,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Indian spoken-language detection models.")
    parser.add_argument(
        "--mode",
        choices=["samples", "manifest"],
        default="samples",
        help="Use built-in public sample suite or a custom JSON manifest.",
    )
    parser.add_argument("--manifest", type=Path, help="Path to ground-truth JSON manifest.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["anuvani:onnx_int8", "anuvani:pytorch", "whisper:base"],
        help="Model specs to benchmark (e.g. anuvani:onnx_int8 anuvani:pytorch whisper:base).",
    )
    parser.add_argument("--window-seconds", type=float, default=5.0)
    parser.add_argument("--overlap-seconds", type=float, default=2.0)
    parser.add_argument("--confidence-threshold", type=float, default=0.55)
    parser.add_argument("--output", type=Path, help="Optional JSON file path for benchmark report.")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="andaaz_bench_") as tmp_dir:
        if args.mode == "manifest":
            if not args.manifest:
                raise SystemExit("--manifest is required when --mode=manifest")
            samples = _load_manifest_suite(args.manifest)
        else:
            samples = _build_builtin_sample_suite(Path(tmp_dir))

        if not samples:
            raise SystemExit("No evaluation samples available.")

        reports: list[dict[str, Any]] = []
        for spec in args.models:
            print(f"\n=== Benchmarking {spec} on {len(samples)} sample(s) ===")
            report = _evaluate_model_spec(
                spec,
                samples,
                window_seconds=args.window_seconds,
                overlap_seconds=args.overlap_seconds,
                confidence_threshold=args.confidence_threshold,
            )
            reports.append(report)
            print(
                f"Accuracy={report['frame_accuracy']:.4f}  Macro-F1={report['macro_f1']:.4f}  "
                f"TransitionAcc={report['transition_accuracy']}  "
                f"Load={report['load_seconds']}s  MeanLat={report['mean_latency_ms']}ms"
            )
            print("Per-language metrics:", json.dumps(report["per_language"], indent=2))
            print("Labels:", report["labels"])
            print("Confusion Matrix:", report["confusion_matrix"])

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(reports, indent=2), encoding="utf-8")
            print(f"\nSaved benchmark report to {args.output}")


if __name__ == "__main__":
    main()
