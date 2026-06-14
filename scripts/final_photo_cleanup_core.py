from __future__ import annotations

from pathlib import Path

from PIL import Image
from PIL.Image import Image as PilImage

from batch_product_backgrounds import flatten_cutout_on_white, remove_detached_edge_artifacts
from final_photo_cleanup_types import BackgroundCutoutModel, FinalBatchConfig, FinalProcessingSummary
from portrait_lip_crop_core import (
    decide_crop_box,
    discover_images,
    output_extension,
    validate_quality,
)
from portrait_lip_crop_types import (
    CropDecision,
    CropReason,
    LandmarkProvider,
    NoImagesFoundError,
    OutputFormat,
    SkipDecision,
)


def build_output_path(
    source_path: Path,
    input_root: Path,
    output_root: Path,
    output_format: OutputFormat,
) -> Path:
    relative = source_path.relative_to(input_root)
    return output_root / relative.parent / f"{source_path.stem}_final{output_extension(output_format)}"


def process_batch(
    config: FinalBatchConfig,
    provider: LandmarkProvider,
    model: BackgroundCutoutModel,
) -> FinalProcessingSummary:
    validate_quality(config.quality)
    images = discover_images(config.input_dir, recursive=config.recursive)
    if not images:
        raise NoImagesFoundError(input_dir=config.input_dir)

    protected_inputs = frozenset(path.resolve() for path in images)
    processed_lower_lip = 0
    processed_fallback = 0
    processed_background_only = 0
    skipped_existing = 0
    skipped_protected_input = 0
    for image_path in images:
        output_path = build_output_path(image_path, config.input_dir, config.output_dir, config.output_format)
        if output_path.resolve() in protected_inputs:
            skipped_protected_input += 1
            continue
        if output_path.exists() and not config.overwrite_output:
            skipped_existing += 1
            continue
        with Image.open(image_path) as image:
            outcome = decide_crop_box(
                *image.size,
                faces=provider.detect_faces(image),
                lip_margin_ratio=config.lip_margin_ratio,
                min_face_confidence=config.min_face_confidence,
                dominant_face_margin=config.dominant_face_margin,
            )
        cutout = model.remove_background(str(image_path))
        match outcome:
            case CropDecision(box=box, reason=reason):
                save_final_image(cutout.crop((box.left, box.top, box.right, box.bottom)), output_path, config)
                match reason:
                    case CropReason.LOWER_LIP:
                        processed_lower_lip += 1
                    case CropReason.FACE_FALLBACK:
                        processed_fallback += 1
            case SkipDecision():
                save_final_image(cutout, output_path, config)
                processed_background_only += 1

    return FinalProcessingSummary(
        processed_lower_lip=processed_lower_lip,
        processed_fallback=processed_fallback,
        processed_background_only=processed_background_only,
        skipped_existing=skipped_existing,
        skipped_protected_input=skipped_protected_input,
        output_dir=config.output_dir,
    )


def save_final_image(cutout: PilImage, output_path: Path, config: FinalBatchConfig) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_image = remove_detached_edge_artifacts(flatten_cutout_on_white(cutout))
    match config.output_format:
        case OutputFormat.JPG:
            final_image.save(output_path, format="JPEG", quality=config.quality, optimize=True)
        case OutputFormat.PNG:
            final_image.save(output_path, format="PNG", optimize=True)
