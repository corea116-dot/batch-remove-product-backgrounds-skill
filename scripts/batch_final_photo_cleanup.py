#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "mediapipe>=0.10.21,<0.11",
#     "numpy>=1.26,<3",
#     "pillow>=10.0",
#     "rich>=13.0",
#     "typer>=0.12",
#     "withoutbg>=1.0.3,<2",
# ]
# ///

# ─── How to run ───
# 1. Download MediaPipe's local face_landmarker.task model.
# 2. Run final local cleanup without cloud upload:
#      uv run batch_final_photo_cleanup.py INPUT_DIR OUTPUT_DIR --model-path face_landmarker.task
# 3. Outputs are <original_stem>_final.jpg by default.
# ──────────────────

from __future__ import annotations

from pathlib import Path

import final_photo_cleanup_core as final
from batch_portrait_lip_crop import (
    MEDIAPIPE_CORE_MIN_CONFIDENCE,
    MediaPipeLandmarkProvider,
)
from batch_product_backgrounds import load_background_removal_model
from final_photo_cleanup_types import FinalBatchConfig
from portrait_lip_crop_core import parse_output_format
from portrait_lip_crop_types import (
    DEFAULT_LIP_MARGIN_RATIO,
    DEFAULT_MIN_FACE_CONFIDENCE,
    DEFAULT_OUTPUT_QUALITY,
    ScriptError,
)

DEFAULT_MODEL_PATH = Path("face_landmarker.task")


def cli(
    input_dir: Path,
    output_dir: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    output_format: str = "jpg",
    recursive: bool = False,
    overwrite_output: bool = False,
    quality: int = DEFAULT_OUTPUT_QUALITY,
    max_faces: int = 2,
    min_detection_confidence: float = DEFAULT_MIN_FACE_CONFIDENCE,
    lip_margin_ratio: float = DEFAULT_LIP_MARGIN_RATIO,
) -> None:
    from rich.console import Console
    import typer

    console = Console()
    try:
        config = FinalBatchConfig(
            input_dir=input_dir,
            output_dir=output_dir,
            output_format=parse_output_format(output_format),
            recursive=recursive,
            overwrite_output=overwrite_output,
            quality=quality,
            min_face_confidence=MEDIAPIPE_CORE_MIN_CONFIDENCE,
            lip_margin_ratio=lip_margin_ratio,
        )
        model = load_background_removal_model()
        with MediaPipeLandmarkProvider(
            model_path=model_path,
            max_faces=max_faces,
            min_detection_confidence=min_detection_confidence,
        ) as provider:
            summary = final.process_batch(config, provider, model)
    except ScriptError as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    fields = [
        "[green]complete[/green]",
        f"processed_lower_lip={summary.processed_lower_lip}",
        f"processed_fallback={summary.processed_fallback}",
        f"processed_background_only={summary.processed_background_only}",
        f"skipped_existing={summary.skipped_existing}",
        f"skipped_protected_input={summary.skipped_protected_input}",
        f"output_dir={summary.output_dir}",
    ]
    console.print(" ".join(fields))


def main() -> None:
    import typer

    typer.run(cli)


if __name__ == "__main__":
    main()
