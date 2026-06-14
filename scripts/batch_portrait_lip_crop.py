#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "mediapipe>=0.10.21,<0.11",
#     "numpy>=1.26,<3",
#     "pillow>=10.0",
#     "rich>=13.0",
#     "typer>=0.12",
# ]
# ///

# ─── How to run ───
# 1. Install uv (if not installed):
#      curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Run directly (no venv, no pip install needed):
#      uv run batch_portrait_lip_crop.py INPUT_DIR OUTPUT_DIR --model-path face_landmarker.task
# 3. Or make executable and run:
#      chmod +x batch_portrait_lip_crop.py && ./batch_portrait_lip_crop.py INPUT_DIR OUTPUT_DIR --model-path face_landmarker.task
# ──────────────────

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Final, Protocol, Self, Sequence

import portrait_lip_crop_core as crop
from portrait_lip_crop_types import (
    DEFAULT_OUTPUT_QUALITY,
    LOWER_LIP_LANDMARKS,
    REQUIRED_LANDMARK_COUNT,
    ScriptError,
)

MEDIAPIPE_ACCEPTED_FACE_CONFIDENCE: Final[float] = 1.0
MEDIAPIPE_CORE_MIN_CONFIDENCE: Final[float] = 0.0
POSE_MOUTH_LEFT_INDEX: Final[int] = 9
POSE_MOUTH_RIGHT_INDEX: Final[int] = 10
POSE_MAX_MOUTH_Y_RATIO: Final[float] = 0.35


class PoseLandmarkLike(Protocol):
    x: float
    y: float
    visibility: float


@dataclass(frozen=True, slots=True)
class MissingModelAssetError(ScriptError):
    model_path: Path

    def __str__(self) -> str:
        return (
            "MediaPipe Face Landmarker model asset not found: "
            f"{self.model_path}. Download face_landmarker.task locally and pass --model-path."
        )


@dataclass(frozen=True, slots=True)
class InvalidMaxFacesError(ScriptError):
    max_faces: int

    def __str__(self) -> str:
        return f"max faces must be at least 1, got {self.max_faces}"


@dataclass(frozen=True, slots=True)
class MediaPipeUnavailableError(ScriptError):
    reason: str

    def __str__(self) -> str:
        return f"MediaPipe Face Landmarker is unavailable: {self.reason}"


class MediaPipeLandmarkProvider:
    def __init__(
        self,
        *,
        model_path: Path,
        max_faces: int,
        min_detection_confidence: float,
    ) -> None:
        if max_faces < 1:
            raise InvalidMaxFacesError(max_faces=max_faces)
        if not model_path.is_file():
            raise MissingModelAssetError(model_path=model_path)
        try:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise MediaPipeUnavailableError(reason=str(exc)) from exc

        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=max_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_detection_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        import mediapipe as mp

        self._pose = mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=2,
            min_detection_confidence=min_detection_confidence,
        )
        self._min_pose_visibility = min_detection_confidence

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._landmarker.close()
        self._pose.close()

    def detect_faces(self, image: crop.PilImage) -> tuple[crop.FaceLandmarks, ...]:
        import mediapipe as mp
        import numpy as np

        rgb_image = image.convert("RGB")
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(rgb_image))
        result = self._landmarker.detect(mp_image)
        faces = tuple(
            crop.FaceLandmarks(
                landmarks=tuple(
                    crop.NormalizedLandmark(x=landmark.x, y=landmark.y)
                    for landmark in face_landmarks
                ),
                confidence=MEDIAPIPE_ACCEPTED_FACE_CONFIDENCE,
            )
            for face_landmarks in result.face_landmarks
        )
        if faces:
            return faces

        pose_result = self._pose.process(np.asarray(rgb_image))
        if pose_result.pose_landmarks is None:
            return ()
        fallback = pose_fallback_face(
            pose_result.pose_landmarks.landmark,
            min_visibility=self._min_pose_visibility,
        )
        if fallback is None:
            return ()
        return (fallback,)


def pose_fallback_face(
    pose_landmarks: Sequence[PoseLandmarkLike],
    min_visibility: float,
) -> crop.FaceLandmarks | None:
    if len(pose_landmarks) <= POSE_MOUTH_RIGHT_INDEX:
        return None
    mouth_left = pose_landmarks[POSE_MOUTH_LEFT_INDEX]
    mouth_right = pose_landmarks[POSE_MOUTH_RIGHT_INDEX]
    if mouth_left.visibility < min_visibility or mouth_right.visibility < min_visibility:
        return None
    if not valid_normalized_point(mouth_left.x, mouth_left.y):
        return None
    if not valid_normalized_point(mouth_right.x, mouth_right.y):
        return None

    lower_lip_y = max(mouth_left.y, mouth_right.y)
    if lower_lip_y > POSE_MAX_MOUTH_Y_RATIO:
        return None
    mouth_x = (mouth_left.x + mouth_right.x) / 2
    landmarks = [
        crop.NormalizedLandmark(x=0.5, y=0.5, present=False)
        for _ in range(REQUIRED_LANDMARK_COUNT)
    ]
    for index in LOWER_LIP_LANDMARKS:
        landmarks[index] = crop.NormalizedLandmark(x=mouth_x, y=lower_lip_y)
    return crop.FaceLandmarks(
        landmarks=tuple(landmarks),
        confidence=MEDIAPIPE_ACCEPTED_FACE_CONFIDENCE,
    )


def valid_normalized_point(x: float, y: float) -> bool:
    return 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0


def cli(
    input_dir: Path,
    output_dir: Path,
    model_path: Path = Path("face_landmarker.task"),
    output_format: str = "jpg",
    recursive: bool = False,
    overwrite_output: bool = False,
    quality: int = DEFAULT_OUTPUT_QUALITY,
    max_faces: int = 2,
    min_detection_confidence: float = crop.DEFAULT_MIN_FACE_CONFIDENCE,
    lip_margin_ratio: float = crop.DEFAULT_LIP_MARGIN_RATIO,
    copy_unreliable: bool = False,
) -> None:
    from rich.console import Console
    import typer

    console = Console()
    try:
        config = crop.BatchConfig(
            input_dir=input_dir,
            output_dir=output_dir,
            output_format=crop.parse_output_format(output_format),
            recursive=recursive,
            overwrite_output=overwrite_output,
            quality=quality,
            min_face_confidence=MEDIAPIPE_CORE_MIN_CONFIDENCE,
            lip_margin_ratio=lip_margin_ratio,
            copy_unreliable=copy_unreliable,
        )
        with MediaPipeLandmarkProvider(
            model_path=model_path,
            max_faces=max_faces,
            min_detection_confidence=min_detection_confidence,
        ) as provider:
            summary = crop.process_batch(config, provider)
    except ScriptError as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        "[green]complete[/green] "
        f"processed_lower_lip={summary.processed_lower_lip} "
        f"processed_fallback={summary.processed_fallback} "
        f"copied_unreliable={summary.copied_unreliable} "
        f"skipped_existing={summary.skipped_existing} "
        f"skipped_protected_input={summary.skipped_protected_input} "
        f"skipped_unreliable={summary.skipped_unreliable} "
        f"output_dir={summary.output_dir}"
    )


def main() -> None:
    import typer

    typer.run(cli)


if __name__ == "__main__":
    main()
