from __future__ import annotations

from pathlib import Path
from typing import Iterable, TypeAlias, assert_never

from portrait_lip_crop_types import (
    DEFAULT_DOMINANT_FACE_MARGIN,
    DEFAULT_LIP_MARGIN_RATIO,
    DEFAULT_MIN_FACE_CONFIDENCE,
    FACE_FALLBACK_LANDMARKS,
    LOWER_LIP_LANDMARKS,
    SUPPORTED_SUFFIXES,
    BatchConfig,
    CropBox,
    CropDecision,
    CropReason,
    FaceLandmarks,
    InputDirectoryMissingError,
    InvalidOutputFormatError,
    InvalidQualityError,
    LandmarkProvider,
    NoImagesFoundError,
    NormalizedLandmark,
    OutputFormat,
    PilImage,
    ProcessingSummary,
    SkipDecision,
    SkipReason,
)

CropOutcome: TypeAlias = CropDecision | SkipDecision


def parse_output_format(value: str) -> OutputFormat:
    normalized = value.lower().lstrip(".")
    try:
        return OutputFormat(normalized)
    except ValueError as exc:
        raise InvalidOutputFormatError(value=value) from exc


def validate_quality(quality: int) -> None:
    if 1 <= quality <= 100:
        return
    raise InvalidQualityError(quality=quality)


def discover_images(input_dir: Path, recursive: bool) -> tuple[Path, ...]:
    if not input_dir.is_dir():
        raise InputDirectoryMissingError(input_dir=input_dir)
    pattern = "**/*" if recursive else "*"
    paths = (
        path
        for path in input_dir.glob(pattern)
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    return tuple(sorted(paths, key=lambda item: item.relative_to(input_dir).as_posix().casefold()))


def build_output_path(
    source_path: Path,
    input_root: Path,
    output_root: Path,
    output_format: OutputFormat,
) -> Path:
    relative = source_path.relative_to(input_root)
    return output_root / relative.parent / f"{source_path.stem}_lipcrop{output_extension(output_format)}"


def output_extension(output_format: OutputFormat) -> str:
    match output_format:
        case OutputFormat.JPG:
            return ".jpg"
        case OutputFormat.PNG:
            return ".png"
        case unreachable:
            assert_never(unreachable)


def decide_crop_box(
    width: int,
    height: int,
    faces: tuple[FaceLandmarks, ...],
    lip_margin_ratio: float = DEFAULT_LIP_MARGIN_RATIO,
    min_face_confidence: float = DEFAULT_MIN_FACE_CONFIDENCE,
    dominant_face_margin: float = DEFAULT_DOMINANT_FACE_MARGIN,
) -> CropOutcome:
    face = select_primary_face(faces, min_face_confidence, dominant_face_margin)
    match face:
        case FaceLandmarks():
            return decide_face_crop(width, height, face, lip_margin_ratio)
        case SkipDecision():
            return face
        case unreachable:
            assert_never(unreachable)


def select_primary_face(
    faces: tuple[FaceLandmarks, ...],
    min_face_confidence: float,
    dominant_face_margin: float,
) -> FaceLandmarks | SkipDecision:
    if not faces:
        return SkipDecision(reason=SkipReason.NO_FACE)
    ranked = tuple(sorted(faces, key=lambda item: item.confidence, reverse=True))
    primary = ranked[0]
    if primary.confidence < min_face_confidence:
        return SkipDecision(reason=SkipReason.LOW_CONFIDENCE)
    if len(ranked) > 1 and primary.confidence - ranked[1].confidence < dominant_face_margin:
        return SkipDecision(reason=SkipReason.AMBIGUOUS_FACES)
    return primary


def decide_face_crop(
    width: int,
    height: int,
    face: FaceLandmarks,
    lip_margin_ratio: float,
) -> CropOutcome:
    lower_lip_top = crop_top_from_landmarks(
        face.landmarks,
        LOWER_LIP_LANDMARKS,
        height,
        margin_pixels=max(1, round(height * lip_margin_ratio)),
    )
    if lower_lip_top is not None:
        return build_decision(width, height, lower_lip_top, CropReason.LOWER_LIP)

    fallback_top = crop_top_from_landmarks(
        face.landmarks,
        FACE_FALLBACK_LANDMARKS,
        height,
        margin_pixels=0,
    )
    if fallback_top is not None:
        return build_decision(width, height, fallback_top, CropReason.FACE_FALLBACK)
    return SkipDecision(reason=SkipReason.MISSING_LANDMARKS)


def crop_top_from_landmarks(
    landmarks: tuple[NormalizedLandmark, ...],
    indices: Iterable[int],
    height: int,
    margin_pixels: int,
) -> int | None:
    pixel_values: list[int] = []
    for index in indices:
        if index >= len(landmarks):
            return None
        landmark = landmarks[index]
        if not landmark.present or not 0.0 <= landmark.y <= 1.0:
            return None
        pixel_values.append(round(landmark.y * height))
    if not pixel_values:
        return None
    return max(pixel_values) + margin_pixels


def build_decision(width: int, height: int, top: int, reason: CropReason) -> CropOutcome:
    clamped_top = min(max(0, top), height - 1)
    if clamped_top >= height - 1:
        return SkipDecision(reason=SkipReason.INVALID_CROP)
    return CropDecision(box=CropBox(left=0, top=clamped_top, right=width, bottom=height), reason=reason)


def process_batch(config: BatchConfig, provider: LandmarkProvider) -> ProcessingSummary:
    validate_quality(config.quality)
    images = discover_images(config.input_dir, recursive=config.recursive)
    if not images:
        raise NoImagesFoundError(input_dir=config.input_dir)

    protected_inputs = resolved_paths(images)
    processed_lower_lip = 0
    processed_fallback = 0
    copied_unreliable = 0
    skipped_existing = 0
    skipped_protected_input = 0
    skipped_unreliable = 0
    for image_path in images:
        output_path = build_output_path(image_path, config.input_dir, config.output_dir, config.output_format)
        if output_path.resolve() in protected_inputs:
            skipped_protected_input += 1
            continue
        if output_path.exists() and not config.overwrite_output:
            skipped_existing += 1
            continue
        with open_image(image_path) as image:
            outcome = decide_crop_box(
                *image.size,
                faces=provider.detect_faces(image),
                lip_margin_ratio=config.lip_margin_ratio,
                min_face_confidence=config.min_face_confidence,
                dominant_face_margin=config.dominant_face_margin,
            )
            match outcome:
                case CropDecision(box=box, reason=reason):
                    save_cropped_image(image, box, output_path, config.output_format, config.quality)
                    match reason:
                        case CropReason.LOWER_LIP:
                            processed_lower_lip += 1
                        case CropReason.FACE_FALLBACK:
                            processed_fallback += 1
                        case unreachable:
                            assert_never(unreachable)
                case SkipDecision():
                    if config.copy_unreliable:
                        save_cropped_image(
                            image,
                            CropBox(left=0, top=0, right=image.width, bottom=image.height),
                            output_path,
                            config.output_format,
                            config.quality,
                        )
                        copied_unreliable += 1
                    else:
                        skipped_unreliable += 1
                case unreachable:
                    assert_never(unreachable)

    return ProcessingSummary(
        processed_lower_lip=processed_lower_lip,
        processed_fallback=processed_fallback,
        copied_unreliable=copied_unreliable,
        skipped_existing=skipped_existing,
        skipped_protected_input=skipped_protected_input,
        skipped_unreliable=skipped_unreliable,
        output_dir=config.output_dir,
    )


def resolved_paths(paths: tuple[Path, ...]) -> frozenset[Path]:
    return frozenset(path.resolve() for path in paths)


def open_image(image_path: Path) -> PilImage:
    from PIL import Image

    return Image.open(image_path)


def save_cropped_image(
    image: PilImage,
    box: CropBox,
    output_path: Path,
    output_format: OutputFormat,
    quality: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cropped = image.crop((box.left, box.top, box.right, box.bottom))
    match output_format:
        case OutputFormat.JPG:
            cropped.convert("RGB").save(output_path, format="JPEG", quality=quality, optimize=True)
        case OutputFormat.PNG:
            cropped.save(output_path, format="PNG", optimize=True)
        case unreachable:
            assert_never(unreachable)
