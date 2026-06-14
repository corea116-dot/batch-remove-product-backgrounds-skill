from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique
from pathlib import Path
from typing import Final, Protocol

from PIL.Image import Image as PilImage

SUPPORTED_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
)
REQUIRED_LANDMARK_COUNT: Final[int] = 478
LOWER_LIP_LANDMARKS: Final[frozenset[int]] = frozenset(
    {17, 84, 91, 146, 181, 314, 321, 375, 405}
)
FACE_FALLBACK_LANDMARKS: Final[frozenset[int]] = frozenset(
    {136, 148, 149, 150, 152, 172, 176, 365, 377, 378, 379, 397, 400}
)
DEFAULT_LIP_MARGIN_RATIO: Final[float] = 0.008
DEFAULT_MIN_FACE_CONFIDENCE: Final[float] = 0.50
DEFAULT_DOMINANT_FACE_MARGIN: Final[float] = 0.15
DEFAULT_OUTPUT_QUALITY: Final[int] = 95


@unique
class OutputFormat(StrEnum):
    JPG = "jpg"
    PNG = "png"


@unique
class CropReason(StrEnum):
    LOWER_LIP = "lower_lip"
    FACE_FALLBACK = "face_fallback"


@unique
class SkipReason(StrEnum):
    NO_FACE = "no_face"
    LOW_CONFIDENCE = "low_confidence"
    AMBIGUOUS_FACES = "ambiguous_faces"
    MISSING_LANDMARKS = "missing_landmarks"
    INVALID_CROP = "invalid_crop"


class ScriptError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class InputDirectoryMissingError(ScriptError):
    input_dir: Path

    def __str__(self) -> str:
        return f"input folder does not exist or is not a directory: {self.input_dir}"


@dataclass(frozen=True, slots=True)
class NoImagesFoundError(ScriptError):
    input_dir: Path

    def __str__(self) -> str:
        return f"no supported image files found in: {self.input_dir}"


@dataclass(frozen=True, slots=True)
class InvalidOutputFormatError(ScriptError):
    value: str

    def __str__(self) -> str:
        allowed = ", ".join(item.value for item in OutputFormat)
        return f"unsupported output format {self.value!r}; use one of: {allowed}"


@dataclass(frozen=True, slots=True)
class InvalidQualityError(ScriptError):
    quality: int

    def __str__(self) -> str:
        return f"jpg quality must be between 1 and 100, got {self.quality}"


@dataclass(frozen=True, slots=True)
class NormalizedLandmark:
    x: float
    y: float
    present: bool = True


@dataclass(frozen=True, slots=True)
class FaceLandmarks:
    landmarks: tuple[NormalizedLandmark, ...]
    confidence: float


@dataclass(frozen=True, slots=True)
class CropBox:
    left: int
    top: int
    right: int
    bottom: int


@dataclass(frozen=True, slots=True)
class CropDecision:
    box: CropBox
    reason: CropReason


@dataclass(frozen=True, slots=True)
class SkipDecision:
    reason: SkipReason


@dataclass(frozen=True, slots=True)
class BatchConfig:
    input_dir: Path
    output_dir: Path
    output_format: OutputFormat = OutputFormat.JPG
    recursive: bool = False
    overwrite_output: bool = False
    quality: int = DEFAULT_OUTPUT_QUALITY
    lip_margin_ratio: float = DEFAULT_LIP_MARGIN_RATIO
    min_face_confidence: float = DEFAULT_MIN_FACE_CONFIDENCE
    dominant_face_margin: float = DEFAULT_DOMINANT_FACE_MARGIN
    copy_unreliable: bool = False


@dataclass(frozen=True, slots=True)
class ProcessingSummary:
    processed_lower_lip: int
    processed_fallback: int
    copied_unreliable: int
    skipped_existing: int
    skipped_protected_input: int
    skipped_unreliable: int
    output_dir: Path


class LandmarkProvider(Protocol):
    def detect_faces(self, image: PilImage) -> tuple[FaceLandmarks, ...]: ...
