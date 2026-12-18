# Indian Spoken Language Detection Engine

## Overview

The Andaaz-SE spoken-language detection engine identifies which languages are spoken in uploaded cooking videos, along with approximate timestamped segments, confidence scores, dominant language, and code-switching detection.

It is implemented inside the existing FastAPI backend (`app/services/language.py`) with clean model abstractions (`app/services/language_models/`) so it runs in-process without extra microservices today, while remaining easy to extract into a standalone service later.

## Architecture

```text
backend/
├── app/
│   ├── api/v1/jobs.py                 # Optional S3 job integration hook
│   ├── core/config.py                 # LANGUAGE_* settings
│   ├── schemas/language.py            # Pydantic output & diagnostic schemas
│   └── services/
│       ├── audio.py                   # FFmpeg extraction (16 kHz mono WAV) & windowing
│       ├── language.py                # LanguageDetector, smoothing, segmentation
│       └── language_models/
│           ├── base.py                # BaseLanguageModel ABC & canonical label mapping
│           ├── anuvani.py             # CIIL/Anuvani-LID (ONNX INT8/FP32 & PyTorch)
│           ├── whisper.py             # OpenAI Whisper baseline adapter
│           └── factory.py             # Configurable model registry & factory
├── scripts/
│   └── benchmark_language.py          # Multi-model benchmarking harness
└── tests/
    └── test_language.py               # Unit & pipeline integration tests
```

## Model Evaluation & Selection

| Candidate | Architecture | Languages | License | Model Size / Footprint | Findings |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`CIIL/Anuvani-LID` (`onnx_int8`)** | 115.6M-param Conformer (INT8 ONNX) | 22 scheduled Indian languages + Indian English (23 labels) | Apache-2.0 | 169.0 MB ONNX | **Selected default.** Fast CPU inference, calibrated confidences, rejects non-Indian/uncertain clips cleanly, no `transformers` or `trust_remote_code` required at runtime. |
| **`CIIL/Anuvani-LID` (`pytorch`)** | 115.6M-param Conformer (PyTorch) | 22 scheduled Indian languages + Indian English (23 labels) | Apache-2.0 | 462.8 MB (`model.safetensors`) | Identical accuracy to ONNX INT8; useful for GPU (`cuda`) inference. Requires `torch`, `transformers`, and `trust_remote_code=True`. |
| **`openai-whisper` (`base`)** | 71.8M-param Encoder-Decoder | 99 languages (misses Bodo, Dogri, Kashmiri, Konkani, Maithili, Manipuri, Odia, Santali) | MIT / Apache-2.0 | ~139 MB (`base`) | **Baseline only.** Requires padding every window to 30s; struggled on short 5s Indian windows and misclassified Bengali as Hindi. |
| `facebook/mms-lid-126` / `256` | ~1B-param wav2vec 2.0 | 126 / 256 languages | **CC-BY-NC-4.0** | ~7.7 GB repo assets | Rejected due to non-commercial license (`CC-BY-NC-4.0`) and heavy memory footprint. |
| `speechbrain/lang-id-voxlingua107-ecapa` | ECAPA-TDNN | 107 languages | Apache-2.0 | 85.2 MB | Lightweight fallback option, but misses several scheduled Indian languages and requires `speechbrain`. |

## Pipeline Stages

1. **Audio Extraction (`app/services/audio.py`)**:
   - Uses FFmpeg (`ffmpeg` on `PATH`, configured `LANGUAGE_FFMPEG_PATH`, or bundled `imageio-ffmpeg`) to normalize any supported video/audio file to **16 kHz, mono, 16-bit PCM WAV**.
   - Explicitly detects and raises typed errors for missing files (`MediaNotFoundError`), missing audio tracks (`NoAudioStreamError`), unsupported extensions (`UnsupportedMediaFormatError`), and corrupted inputs (`CorruptedMediaError`).
2. **Overlapping Windowing (`slice_audio_windows`)**:
   - Default: **5.0s window**, **2.0s overlap** (3.0s hop), configurable via `LANGUAGE_WINDOW_SECONDS` and `LANGUAGE_OVERLAP_SECONDS`.
   - Computes window RMS energy to flag silent windows without invoking inference.
3. **Model Inference (`BaseLanguageModel`)**:
   - `AnuvaniLanguageModel` and `WhisperLanguageModel` expose `load()` and `predict(audio_path: str)` and normalize output labels/codes consistently across all 22 scheduled Indian languages + English.
4. **Temporal Smoothing & Segmentation (`segment_window_predictions`)**:
   - Smooths overlapping window probability distributions while preserving sharp high-confidence (`>= 0.75`) code-switching transitions.
   - Maps low-confidence (`< LANGUAGE_CONFIDENCE_THRESHOLD`, default `0.55`) or silent windows to `"unknown"` (`is_uncertain=True`).
   - Resolves adjacent segment transitions at the overlap midpoint and suppresses isolated single-window ABA oscillations.
   - Boundaries are explicitly tagged `boundary_granularity="window-level"` (not word-level alignment).

## Usage

### Python Internal Service Interface

```python
from app.services.language import LanguageDetector

detector = LanguageDetector()
result = detector.detect_segments("cooking_video.mp4")
print(result.model_dump())
```

### Configuration (`.env`)

```env
LANGUAGE_MODEL_BACKEND=anuvani
LANGUAGE_ANUVANI_RUNTIME=onnx_int8
LANGUAGE_WHISPER_MODEL_SIZE=base
LANGUAGE_DEVICE=auto
LANGUAGE_WINDOW_SECONDS=5.0
LANGUAGE_OVERLAP_SECONDS=2.0
LANGUAGE_CONFIDENCE_THRESHOLD=0.55
LANGUAGE_SMOOTHING_WINDOW=3
LANGUAGE_MIN_SEGMENT_DURATION=2.0
LANGUAGE_JOB_INTEGRATION_ENABLED=false
```

Set `LANGUAGE_JOB_INTEGRATION_ENABLED=true` to automatically run language detection inside the background job pipeline (`app/api/v1/jobs.py`) after S3 upload and persist `language_detection` onto the DynamoDB job record.

## Running Locally

```bash
cd backend
pytest -v
```

Run the multi-model benchmark on public FLEURS/LibriSpeech clips plus a synthesized code-switched MP4:

```bash
cd backend
python scripts/benchmark_language.py --mode samples --models anuvani:onnx_int8 anuvani:pytorch whisper:base
```

## Measured Benchmark Results (`--mode samples`, CPU)

Evaluated across 7 identical media items: 5 FLEURS Indian language clips (`hi_in`, `te_in`, `ta_in`, `bn_in`, `mr_in` from `CIIL/Anuvani-LID`), 1 North American English clip (`hf-internal-testing/librispeech_asr_dummy`), and 1 synthesized 24s code-switched MP4 (`Telugu [0-8s] -> Hindi [8-16s] -> Tamil [16-24s]`).

| Model Spec | Frame Accuracy (all 7 clips) | Macro-F1 | Transition Accuracy (within 3s) | Load Time | Mean Clip Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `anuvani:onnx_int8` | **0.8406** | **0.6672** | **1.0000 (2/2)** | **1.521 s** | **312.3 ms** |
| `anuvani:pytorch` | **0.8406** | **0.6672** | **1.0000 (2/2)** | 14.266 s | 547.6 ms |
| `whisper:base` | 0.4638 | 0.4175 | 0.0000 (0/2) | 2.025 s | 898.3 ms |

Notes from observed output:
- Both `anuvani:onnx_int8` and `anuvani:pytorch` achieved **100% clip accuracy** on all 5 Indian language FLEURS clips (`Hindi`, `Telugu`, `Tamil`, `Bengali`, `Marathi`) and correctly detected both switches in the 24s `Telugu -> Hindi -> Tamil` MP4 (`0-10s Telugu`, `10-13s Hindi`, `13-24s Tamil`) in **886.1 ms** (`onnx_int8`).
- On the US English LibriSpeech clip, `Anuvani-LID` returned low confidence (`0.3732`, below `0.55`) and marked it `"unknown"` because it is calibrated specifically for Indian English; `whisper:base` scored `1.0` on US English, `0.0` on Bengali (predicted Hindi) and Marathi (predicted unknown), and missed short 5s Indian windows.

## Cooking Video Evaluation Strategy

To benchmark against real cooking videos (containing background music, sizzling/utensil noise, regional accents, multi-speaker dialogue, and Indian-language/English code-switching):

1. Annotate ground-truth timestamped language segments in a JSON manifest (see `scripts/benchmark_language.py` docstring).
2. Include clean single-language cooking clips, noisy kitchen clips, code-switched clips (e.g., Telugu+English, Hindi+English, Tamil+Hindi), and silence/music-only segments.
3. Run:
   ```bash
   python scripts/benchmark_language.py --mode manifest --manifest path/to/cooking_manifest.json --models anuvani:onnx_int8 whisper:base --output report.json
   ```
4. Track frame accuracy, macro-F1, per-language precision/recall, confusion matrix, transition accuracy, latency, and memory footprint across releases.
