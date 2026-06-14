from __future__ import annotations

from dataclasses import dataclass
import tempfile
import unittest
from pathlib import Path

import batch_portrait_lip_crop as cli
import portrait_lip_crop_core as crop
from portrait_lip_crop_types import (
    FACE_FALLBACK_LANDMARKS,
    LOWER_LIP_LANDMARKS,
    REQUIRED_LANDMARK_COUNT,
)


@dataclass(frozen=True, slots=True)
class FakePoseLandmark:
    x: float = 0.5
    y: float = 0.5
    visibility: float = 1.0


class FakeLandmarkProvider:
    def __init__(self, faces: tuple[crop.FaceLandmarks, ...]) -> None:
        self._faces = faces

    def detect_faces(self, image: crop.PilImage) -> tuple[crop.FaceLandmarks, ...]:
        return self._faces


def make_face(
    *,
    lower_lip_y: float | None = 0.42,
    fallback_y: float | None = 0.72,
    confidence: float = 0.95,
) -> crop.FaceLandmarks:
    landmarks = [
        crop.NormalizedLandmark(x=0.5, y=0.5, present=False)
        for _ in range(REQUIRED_LANDMARK_COUNT)
    ]
    if lower_lip_y is not None:
        for index in LOWER_LIP_LANDMARKS:
            landmarks[index] = crop.NormalizedLandmark(x=0.5, y=lower_lip_y)
    if fallback_y is not None:
        for index in FACE_FALLBACK_LANDMARKS:
            landmarks[index] = crop.NormalizedLandmark(x=0.5, y=fallback_y)
    return crop.FaceLandmarks(landmarks=tuple(landmarks), confidence=confidence)


class PortraitLipCropTest(unittest.TestCase):
    def test_discovers_supported_images_when_folder_has_mixed_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "b.txt").write_text("skip", encoding="utf-8")
            (root / "c.PNG").write_bytes(b"png")
            (root / "a.jpg").write_bytes(b"jpg")
            (root / "nested").mkdir()
            (root / "nested" / "d.webp").write_bytes(b"webp")

            found = crop.discover_images(root, recursive=False)

        self.assertEqual([path.name for path in found], ["a.jpg", "c.PNG"])

    def test_builds_lipcrop_output_path_without_overwriting_original(self) -> None:
        input_root = Path("/shop/raw")
        output_root = Path("/shop/edited")
        source = input_root / "models" / "front.jpeg"

        result = crop.build_output_path(source, input_root, output_root, crop.OutputFormat.JPG)

        self.assertEqual(result, output_root / "models" / "front_lipcrop.jpg")

    def test_crop_decision_uses_lower_lip_and_preserves_full_width(self) -> None:
        face = make_face(lower_lip_y=0.40, fallback_y=0.75)

        result = crop.decide_crop_box(width=80, height=100, faces=(face,))

        self.assertEqual(
            result,
            crop.CropDecision(
                box=crop.CropBox(left=0, top=41, right=80, bottom=100),
                reason=crop.CropReason.LOWER_LIP,
            ),
        )

    def test_crop_decision_uses_face_fallback_when_lower_lip_missing(self) -> None:
        face = make_face(lower_lip_y=None, fallback_y=0.70)

        result = crop.decide_crop_box(width=80, height=100, faces=(face,))

        self.assertEqual(
            result,
            crop.CropDecision(
                box=crop.CropBox(left=0, top=70, right=80, bottom=100),
                reason=crop.CropReason.FACE_FALLBACK,
            ),
        )

    def test_crop_decision_skips_ambiguous_multiple_faces(self) -> None:
        first = make_face(confidence=0.95)
        second = make_face(confidence=0.91)

        result = crop.decide_crop_box(width=80, height=100, faces=(first, second))

        self.assertEqual(result, crop.SkipDecision(reason=crop.SkipReason.AMBIGUOUS_FACES))

    def test_process_batch_writes_only_cropped_files_and_preserves_original(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            source = input_dir / "portrait.jpg"
            Image.new("RGB", (20, 30), "blue").save(source)
            before = source.read_bytes()

            summary = crop.process_batch(
                crop.BatchConfig(input_dir=input_dir, output_dir=output_dir),
                FakeLandmarkProvider((make_face(lower_lip_y=0.50),)),
            )

            output = output_dir / "portrait_lipcrop.jpg"
            self.assertEqual(summary.processed_lower_lip, 1)
            self.assertEqual(summary.processed_fallback, 0)
            self.assertEqual(summary.skipped_unreliable, 0)
            self.assertTrue(output.exists())
            self.assertEqual(source.read_bytes(), before)
            self.assertFalse(any(output_dir.glob("*.csv")))
            self.assertFalse(any(output_dir.glob("*.json")))
            with Image.open(output) as cropped:
                self.assertEqual(cropped.size, (20, 14))

    def test_process_batch_skips_existing_outputs_by_default(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            output_dir.mkdir()
            Image.new("RGB", (20, 30), "blue").save(input_dir / "portrait.jpg")
            existing = output_dir / "portrait_lipcrop.jpg"
            existing.write_bytes(b"keep")

            summary = crop.process_batch(
                crop.BatchConfig(input_dir=input_dir, output_dir=output_dir),
                FakeLandmarkProvider((make_face(),)),
            )

            self.assertEqual(summary.skipped_existing, 1)
            self.assertEqual(existing.read_bytes(), b"keep")

    def test_process_batch_never_overwrites_input_collision_even_when_overwrite_enabled(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "portrait.jpg"
            protected = root / "portrait_lipcrop.jpg"
            Image.new("RGB", (20, 30), "blue").save(source)
            Image.new("RGB", (20, 30), "red").save(protected)
            protected_before = protected.read_bytes()

            summary = crop.process_batch(
                crop.BatchConfig(input_dir=root, output_dir=root, overwrite_output=True),
                FakeLandmarkProvider((make_face(),)),
            )

            self.assertEqual(summary.skipped_protected_input, 1)
            self.assertEqual(protected.read_bytes(), protected_before)

    def test_process_batch_can_copy_unreliable_detail_shots_when_requested(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            source = input_dir / "detail.jpg"
            Image.new("RGB", (20, 30), "green").save(source)

            summary = crop.process_batch(
                crop.BatchConfig(
                    input_dir=input_dir,
                    output_dir=output_dir,
                    copy_unreliable=True,
                ),
                FakeLandmarkProvider(()),
            )

            output = output_dir / "detail_lipcrop.jpg"
            self.assertEqual(summary.copied_unreliable, 1)
            self.assertEqual(summary.skipped_unreliable, 0)
            self.assertTrue(output.exists())
            with Image.open(output) as copied:
                self.assertEqual(copied.size, (20, 30))

    def test_pose_fallback_builds_lower_lip_landmarks_for_full_body_photos(self) -> None:
        landmarks = [FakePoseLandmark() for _ in range(33)]
        landmarks[cli.POSE_MOUTH_LEFT_INDEX] = FakePoseLandmark(x=0.45, y=0.20)
        landmarks[cli.POSE_MOUTH_RIGHT_INDEX] = FakePoseLandmark(x=0.55, y=0.22)

        face = cli.pose_fallback_face(landmarks, min_visibility=0.5)

        self.assertIsNotNone(face)
        assert face is not None
        result = crop.decide_crop_box(width=100, height=200, faces=(face,))
        self.assertEqual(
            result,
            crop.CropDecision(
                box=crop.CropBox(left=0, top=46, right=100, bottom=200),
                reason=crop.CropReason.LOWER_LIP,
            ),
        )

    def test_pose_fallback_rejects_low_visibility_mouth_landmarks(self) -> None:
        landmarks = [FakePoseLandmark() for _ in range(33)]
        landmarks[cli.POSE_MOUTH_LEFT_INDEX] = FakePoseLandmark(visibility=0.20)
        landmarks[cli.POSE_MOUTH_RIGHT_INDEX] = FakePoseLandmark(visibility=0.90)

        face = cli.pose_fallback_face(landmarks, min_visibility=0.5)

        self.assertIsNone(face)

    def test_pose_fallback_rejects_implausibly_low_mouth_for_detail_shots(self) -> None:
        landmarks = [FakePoseLandmark() for _ in range(33)]
        landmarks[cli.POSE_MOUTH_LEFT_INDEX] = FakePoseLandmark(y=0.68)
        landmarks[cli.POSE_MOUTH_RIGHT_INDEX] = FakePoseLandmark(y=0.70)

        face = cli.pose_fallback_face(landmarks, min_visibility=0.5)

        self.assertIsNone(face)


if __name__ == "__main__":
    unittest.main()
