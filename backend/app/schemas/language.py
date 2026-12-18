from pydantic import BaseModel, Field


class LanguageCandidate(BaseModel):
    """Candidate language prediction with probability score."""

    language: str = Field(..., description="Canonical language name (e.g. 'Telugu').")
    language_code: str | None = Field(default=None, description="ISO language code (e.g. 'te').")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence probability.")


class WindowPrediction(BaseModel):
    """Window-level language prediction before or after temporal smoothing."""

    start: float = Field(..., ge=0.0, description="Window start time in seconds.")
    end: float = Field(..., ge=0.0, description="Window end time in seconds.")
    language: str = Field(..., description="Predicted language name or 'unknown'.")
    language_code: str | None = Field(default=None, description="ISO language code or 'unk'.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score for the prediction.")
    is_uncertain: bool = Field(
        default=False,
        description="True when confidence falls below threshold or window is silent.",
    )
    is_silent: bool = Field(default=False, description="True when audio energy is below silence threshold.")
    top_candidates: list[LanguageCandidate] = Field(
        default_factory=list,
        description="Top candidate languages for this window.",
    )


class LanguageSegment(BaseModel):
    """Contiguous timestamped language segment produced by window aggregation."""

    start: float = Field(..., ge=0.0, description="Segment start timestamp in seconds.")
    end: float = Field(..., ge=0.0, description="Segment end timestamp in seconds.")
    language: str = Field(..., description="Detected language name or 'unknown'.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Aggregated segment confidence.")
    language_code: str | None = Field(default=None, description="ISO language code or 'unk'.")
    is_uncertain: bool = Field(
        default=False,
        description="True if segment confidence is below threshold or silent.",
    )
    window_count: int = Field(
        default=1,
        ge=1,
        description="Number of overlapping windows merged into this segment.",
    )


class ModelMetadata(BaseModel):
    """Metadata describing the model and windowing configuration used for detection."""

    name: str = Field(..., description="Adapter backend name (e.g. 'anuvani-lid', 'whisper').")
    model_id: str = Field(..., description="Model identifier or checkpoint name.")
    runtime: str = Field(..., description="Execution runtime (e.g. 'onnx_int8', 'pytorch').")
    device: str = Field(..., description="Execution device ('cpu' or 'cuda').")
    supported_languages: list[str] = Field(
        default_factory=list,
        description="Languages supported by the selected model.",
    )
    window_seconds: float = Field(..., gt=0.0, description="Inference window duration in seconds.")
    overlap_seconds: float = Field(..., ge=0.0, description="Overlap between adjacent windows in seconds.")
    confidence_threshold: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Minimum confidence required for non-uncertain prediction.",
    )
    boundary_granularity: str = Field(
        default="window-level",
        description="Indicates approximate window-level boundaries rather than word-level alignment.",
    )


class LanguageDetectionResult(BaseModel):
    """Structured spoken-language detection result for a video or audio asset."""

    video_duration: float = Field(..., ge=0.0, description="Total media duration in seconds.")
    dominant_language: str = Field(..., description="Dominant spoken language or 'unknown'.")
    languages_detected: list[str] = Field(
        default_factory=list,
        description="Unique confident languages detected, ordered by speaking duration.",
    )
    language_shares: dict[str, float] = Field(
        default_factory=dict,
        description="Fraction of detected speaking duration per language.",
    )
    has_code_switching: bool = Field(
        default=False,
        description="True when more than one confident language is detected.",
    )
    segments: list[LanguageSegment] = Field(
        default_factory=list,
        description="Chronological timestamped language segments.",
    )
    window_predictions: list[WindowPrediction] = Field(
        default_factory=list,
        description="Underlying window-level predictions for diagnostics.",
    )
    model_metadata: ModelMetadata
