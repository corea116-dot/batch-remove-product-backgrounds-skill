from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PIL.Image import Image as PilImage

from portrait_lip_crop_types import (
    DEFAULT_DOMINANT_FACE_MARGIN,
    DEFAULT_LIP_MARGIN_RATIO,
    DEFAULT_MIN_FACE_CONFIDENCE,
    DEFAULT_OUTPUT_QUALITY,
    OutputFormat,
)


class BackgroundCutoutModel(Protocol):
    def remove_background(self, image_path: str) -> PilImage: ...


@dataclass(frozen=True, slots=True)
class FinalBatchConfig:
    input_dir: Path
    output_dir: Path
    output_format: OutputFormat = OutputFormat.JPG
    recursive: bool = False
    overwrite_output: bool = False
    quality: int = DEFAULT_OUTPUT_QUALITY
    lip_margin_ratio: float = DEFAULT_LIP_MARGIN_RATIO
    min_face_confidence: float = DEFAULT_MIN_FACE_CONFIDENCE
    dominant_face_margin: float = DEFAULT_DOMINANT_FACE_MARGIN


@dataclass(frozen=True, slots=True)
class FinalProcessingSummary:
    processed_lower_lip: int
    processed_fallback: int
    processed_background_only: int
    skipped_existing: int
    skipped_protected_input: int
    output_dir: Path
