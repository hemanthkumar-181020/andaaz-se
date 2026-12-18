from __future__ import annotations

import logging
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16_000
TARGET_CHANNELS = 1
SUPPORTED_MEDIA_EXTENSIONS = frozenset(
    {
        ".mp4",
        ".mkv",
        ".mov",
        ".avi",
        ".webm",
        ".flv",
        ".m4v",
        ".ts",
        ".wav",
        ".mp3",
        ".m4a",
        ".aac",
        ".flac",
        ".ogg",
        ".opus",
        ".wma",
    }
)


class AudioProcessingError(RuntimeError):
    """Base error for audio extraction and preprocessing failures."""


class MediaNotFoundError(AudioProcessingError, FileNotFoundError):
    """Raised when the input audio or video file does not exist."""


class UnsupportedMediaFormatError(AudioProcessingError):
    """Raised when the input media container or codec is unsupported."""


class NoAudioStreamError(AudioProcessingError):
    """Raised when a video file contains no audio stream."""


class CorruptedMediaError(AudioProcessingError):
    """Raised when FFmpeg cannot decode a corrupted or empty media file."""


@dataclass(frozen=True)
class AudioWindow:
    """Single sliding audio window extracted to a normalized 16 kHz mono WAV file."""

    index: int
    start: float
    end: float
    audio_path: Path
    rms_energy: float
    is_silent: bool


def resolve_ffmpeg_binary(ffmpeg_path: str | None = None) -> str:
    """Locate an executable FFmpeg binary from config, system PATH, or imageio-ffmpeg."""
    if ffmpeg_path:
        candidate = Path(ffmpeg_path)
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(ffmpeg_path)
        if found:
            return found
        raise AudioProcessingError(f"Configured FFmpeg executable not found: {ffmpeg_path}")

    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).is_file():
            return bundled
    except ImportError:
        pass

    raise AudioProcessingError(
        "FFmpeg executable not found. Install FFmpeg on PATH or install 'imageio-ffmpeg'."
    )


def _is_normalized_pcm_wav(
    wav_path: Path,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    channels: int = TARGET_CHANNELS,
) -> bool:
    """Return True when wav_path is already a readable PCM-16 WAV at the target format."""
    if wav_path.suffix.lower() != ".wav":
        return False
    try:
        with wave.open(str(wav_path), "rb") as wf:
            return (
                wf.getnchannels() == channels
                and wf.getframerate() == sample_rate
                and wf.getsampwidth() == 2
                and wf.getnframes() > 0
            )
    except (wave.Error, EOFError, OSError):
        return False


def get_wav_duration(wav_path: str | Path) -> float:
    """Read exact duration in seconds from a WAV file header."""
    path = Path(wav_path)
    if not path.is_file():
        raise MediaNotFoundError(f"WAV file not found: {path}")
    try:
        with wave.open(str(path), "rb") as wf:
            rate = wf.getframerate()
            frames = wf.getnframes()
            if rate <= 0:
                raise CorruptedMediaError(f"Invalid WAV sample rate ({rate}) in {path}")
            return frames / float(rate)
    except wave.Error as exc:
        raise CorruptedMediaError(f"Invalid or corrupted WAV file '{path}': {exc}") from exc


def read_wav_mono_float32(wav_path: str | Path) -> tuple[np.ndarray, int]:
    """Read a PCM-16 WAV file into a float32 waveform in [-1.0, 1.0]."""
    path = Path(wav_path)
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sample_rate = wf.getframerate()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth != 2:
        raise AudioProcessingError(
            f"Expected 16-bit PCM WAV (sampwidth=2), got sampwidth={sampwidth} for {path}"
        )
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, sample_rate


def load_audio_16k_mono(audio_path: str | Path) -> np.ndarray:
    """Load an audio file as a 16 kHz mono float32 waveform without shelling out to FFmpeg."""
    path = Path(audio_path)
    if path.suffix.lower() == ".wav":
        try:
            wav, sr = read_wav_mono_float32(path)
            if sr == TARGET_SAMPLE_RATE:
                return wav
        except (wave.Error, EOFError, OSError, AudioProcessingError):
            pass

    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != TARGET_SAMPLE_RATE:
        from math import gcd
        from scipy.signal import resample_poly

        divisor = gcd(int(sr), TARGET_SAMPLE_RATE)
        wav = resample_poly(wav, TARGET_SAMPLE_RATE // divisor, int(sr) // divisor).astype(
            np.float32
        )
    return wav.astype(np.float32, copy=False)


def write_wav_mono_int16(
    wav_path: str | Path,
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Path:
    """Write a float32 [-1, 1] or int16 mono waveform as a 16-bit PCM WAV file."""
    path = Path(wav_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if samples.dtype != np.int16:
        clipped = np.clip(samples, -1.0, 1.0)
        pcm = (clipped * 32767.0).astype(np.int16)
    else:
        pcm = samples

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def _classify_ffmpeg_failure(stderr: str, input_path: Path) -> AudioProcessingError:
    """Map FFmpeg stderr diagnostics to specific audio processing exceptions."""
    lower = stderr.lower()
    no_audio_markers = (
        "does not contain any stream",
        "matches no streams",
        "output file does not contain any stream",
        "stream specifier ':a' in filtergraph",
    )
    if any(marker in lower for marker in no_audio_markers):
        return NoAudioStreamError(f"Media file contains no audio stream: {input_path}")

    unsupported_markers = (
        "invalid data found when processing input",
        "moov atom not found",
        "could not find codec parameters",
        "error while decoding",
        "end of file",
    )
    if any(marker in lower for marker in unsupported_markers):
        return CorruptedMediaError(f"Corrupted or unreadable media file '{input_path}': {stderr.strip()}")

    if "unknown format" in lower or "invalid argument" in lower:
        return UnsupportedMediaFormatError(
            f"Unsupported media format for '{input_path}': {stderr.strip()}"
        )

    return CorruptedMediaError(f"FFmpeg failed on '{input_path}': {stderr.strip()}")


def extract_audio_to_wav(
    input_path: str | Path,
    output_path: str | Path,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    channels: int = TARGET_CHANNELS,
    ffmpeg_path: str | None = None,
    timeout_seconds: float = 300.0,
) -> Path:
    """Extract and normalize audio from a video or audio file to mono 16 kHz PCM WAV."""
    src = Path(input_path)
    dst = Path(output_path)

    if not src.is_file():
        raise MediaNotFoundError(f"Input media file not found: {src}")
    if src.stat().st_size == 0:
        raise CorruptedMediaError(f"Input media file is empty: {src}")

    ext = src.suffix.lower()
    if ext and ext not in SUPPORTED_MEDIA_EXTENSIONS:
        raise UnsupportedMediaFormatError(
            f"Unsupported media extension '{ext}' for '{src}'. "
            f"Supported: {sorted(SUPPORTED_MEDIA_EXTENSIONS)}"
        )

    if _is_normalized_pcm_wav(src, sample_rate=sample_rate, channels=channels):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        return dst

    ffmpeg_bin = resolve_ffmpeg_binary(ffmpeg_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-vn",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-acodec",
        "pcm_s16le",
        "-f",
        "wav",
        str(dst),
    ]

    logger.debug("Extracting normalized audio with FFmpeg: %s -> %s", src, dst)
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioProcessingError(
            f"FFmpeg audio extraction timed out after {timeout_seconds}s for {src}"
        ) from exc
    except OSError as exc:
        raise AudioProcessingError(f"Failed to invoke FFmpeg binary '{ffmpeg_bin}': {exc}") from exc

    if completed.returncode != 0:
        raise _classify_ffmpeg_failure(completed.stderr, src)

    if not dst.is_file() or dst.stat().st_size <= 44:
        raise CorruptedMediaError(f"Extracted WAV audio is empty for '{src}'.")

    duration = get_wav_duration(dst)
    if duration <= 0.0:
        raise NoAudioStreamError(f"Extracted audio has zero duration for '{src}'.")

    return dst


def slice_audio_windows(
    wav_path: str | Path,
    output_dir: str | Path,
    *,
    window_seconds: float = 5.0,
    overlap_seconds: float = 2.0,
    min_tail_seconds: float = 1.0,
    silence_rms_threshold: float = 1e-4,
) -> list[AudioWindow]:
    """Slice a normalized 16 kHz mono WAV file into overlapping window WAV files."""
    if window_seconds <= 0.0:
        raise ValueError(f"window_seconds must be positive, got {window_seconds}")
    if overlap_seconds < 0.0 or overlap_seconds >= window_seconds:
        raise ValueError(
            f"overlap_seconds must satisfy 0 <= overlap < window_seconds "
            f"(got overlap={overlap_seconds}, window={window_seconds})"
        )

    samples, sample_rate = read_wav_mono_float32(wav_path)
    total_samples = len(samples)
    if total_samples == 0:
        raise NoAudioStreamError(f"Audio file contains no samples: {wav_path}")

    window_samples = max(1, int(round(window_seconds * sample_rate)))
    hop_samples = max(1, int(round((window_seconds - overlap_seconds) * sample_rate)))
    min_tail_samples = int(round(min_tail_seconds * sample_rate))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spans: list[tuple[int, int]] = []
    if total_samples <= window_samples:
        spans.append((0, total_samples))
    else:
        pos = 0
        while pos + window_samples <= total_samples:
            spans.append((pos, pos + window_samples))
            pos += hop_samples

        last_end = spans[-1][1]
        remaining = total_samples - last_end
        if remaining >= min_tail_samples:
            tail_start = min(pos, max(0, total_samples - min_tail_samples))
            if tail_start < total_samples and (tail_start, total_samples) != spans[-1]:
                spans.append((tail_start, total_samples))

    windows: list[AudioWindow] = []
    for idx, (start_idx, end_idx) in enumerate(spans):
        chunk = samples[start_idx:end_idx]
        rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64)))) if len(chunk) else 0.0
        window_path = out_dir / f"window_{idx:04d}.wav"
        write_wav_mono_int16(window_path, chunk, sample_rate=sample_rate)
        windows.append(
            AudioWindow(
                index=idx,
                start=round(start_idx / sample_rate, 3),
                end=round(end_idx / sample_rate, 3),
                audio_path=window_path,
                rms_energy=rms,
                is_silent=rms < silence_rms_threshold,
            )
        )
    return windows
