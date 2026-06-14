from __future__ import annotations

from dataclasses import dataclass
import tempfile
import unittest
from pathlib import Path
from typing import cast

from PIL.Image import Image as PilImage
from PIL import Image

import final_photo_cleanup_core as final
from final_photo_cleanup_types import FinalBatchConfig
from portrait_lip_crop_types import (
    FACE_FALLBACK_LANDMARKS,
    FaceLandmarks,
    LOWER_LIP_LANDMARKS,
    NormalizedLandmark,
    OutputFormat,
    REQUIRED_LANDMARK_COUNT,
)


class FakeBackgroundModel:
    def __init__(self) -> None:
        self.calls: list[Path] = []

    def remove_background(self, image_path: str) -> PilImage:
        source = Path(image_path)
        self.calls.append(source)
        with Image.open(source) as image:
            rgba = image.convert("RGBA")
        rgba.putpixel((0, 0), (0, 0, 0, 0))
        return rgba


class DetachedEdgeArtifactBackgroundModel:
    def remove_background(self, image_path: str) -> PilImage:
        with Image.open(image_path) as image:
            width, height = image.size
        cutout = Image.new("RGBA", (width, height), (255, 255, 255, 0))
        for x in range(3):
            for y in range(3):
                cutout.putpixel((x, y), (8, 8, 8, 255))
        return cutout


class ConnectedEdgeDetailBackgroundModel:
    def remove_background(self, image_path: str) -> PilImage:
        with Image.open(image_path) as image:
            width, height = image.size
        cutout = Image.new("RGBA", (width, height), (255, 255, 255, 0))
        for x in range(2, 12):
            for y in range(2, 12):
                cutout.putpixel((x, y), (8, 8, 8, 255))
        for x in range(3):
            for y in range(5, 8):
                cutout.putpixel((x, y), (8, 8, 8, 255))
        return cutout


class FakeLandmarkProvider:
    def __init__(self, faces: tuple[FaceLandmarks, ...]) -> None:
        self._faces: tuple[FaceLandmarks, ...] = faces

    def detect_faces(self, image: PilImage) -> tuple[FaceLandmarks, ...]:
        _ = image
        return self._faces


def make_face(
    *,
    lower_lip_y: float | None = 0.42,
    fallback_y: float | None = 0.72,
    confidence: float = 0.95,
) -> FaceLandmarks:
    landmarks = [
        NormalizedLandmark(x=0.5, y=0.5, present=False)
        for _ in range(REQUIRED_LANDMARK_COUNT)
    ]
    if lower_lip_y is not None:
        for index in LOWER_LIP_LANDMARKS:
            landmarks[index] = NormalizedLandmark(x=0.5, y=lower_lip_y)
    if fallback_y is not None:
        for index in FACE_FALLBACK_LANDMARKS:
            landmarks[index] = NormalizedLandmark(x=0.5, y=fallback_y)
    return FaceLandmarks(landmarks=tuple(landmarks), confidence=confidence)


@dataclass(frozen=True, slots=True)
class BatchFixture:
    root: Path
    input_dir: Path
    output_dir: Path
    source: Path


def make_fixture() -> BatchFixture:
    root = Path(tempfile.mkdtemp())
    input_dir = root / "input"
    output_dir = root / "output"
    input_dir.mkdir()
    source = input_dir / "portrait.jpg"
    Image.new("RGB", (20, 30), "blue").save(source)
    return BatchFixture(root=root, input_dir=input_dir, output_dir=output_dir, source=source)


class FinalPhotoCleanupTest(unittest.TestCase):
    def test_builds_final_output_path_without_overwriting_original(self) -> None:
        input_root = Path("/shop/raw")
        output_root = Path("/shop/edited")
        source = input_root / "models" / "front.jpeg"

        result = final.build_output_path(source, input_root, output_root, OutputFormat.JPG)

        self.assertEqual(result, output_root / "models" / "front_final.jpg")

    def test_process_batch_applies_background_then_lower_lip_crop_and_white_background(self) -> None:
        fixture = make_fixture()
        try:
            before = fixture.source.read_bytes()
            model = FakeBackgroundModel()

            summary = final.process_batch(
                FinalBatchConfig(
                    input_dir=fixture.input_dir,
                    output_dir=fixture.output_dir,
                ),
                FakeLandmarkProvider((make_face(lower_lip_y=0.50),)),
                model,
            )

            output = fixture.output_dir / "portrait_final.jpg"
            self.assertEqual(model.calls, [fixture.source])
            self.assertEqual(summary.processed_lower_lip, 1)
            self.assertEqual(summary.processed_fallback, 0)
            self.assertEqual(summary.processed_background_only, 0)
            self.assertTrue(output.exists())
            self.assertEqual(fixture.source.read_bytes(), before)
            self.assertFalse(any(fixture.output_dir.glob("*.csv")))
            self.assertFalse(any(fixture.output_dir.glob("*.json")))
            with Image.open(output) as cleaned:
                self.assertEqual(cleaned.mode, "RGB")
                self.assertEqual(cleaned.size, (20, 14))
        finally:
            import shutil

            shutil.rmtree(fixture.root)

    def test_process_batch_uses_face_fallback_crop_when_lower_lip_missing(self) -> None:
        fixture = make_fixture()
        try:
            summary = final.process_batch(
                FinalBatchConfig(input_dir=fixture.input_dir, output_dir=fixture.output_dir),
                FakeLandmarkProvider((make_face(lower_lip_y=None, fallback_y=0.70),)),
                FakeBackgroundModel(),
            )

            output = fixture.output_dir / "portrait_final.jpg"
            self.assertEqual(summary.processed_lower_lip, 0)
            self.assertEqual(summary.processed_fallback, 1)
            with Image.open(output) as cleaned:
                self.assertEqual(cleaned.size, (20, 9))
        finally:
            import shutil

            shutil.rmtree(fixture.root)

    def test_process_batch_keeps_detail_shots_full_frame_with_background_only(self) -> None:
        fixture = make_fixture()
        try:
            summary = final.process_batch(
                FinalBatchConfig(input_dir=fixture.input_dir, output_dir=fixture.output_dir),
                FakeLandmarkProvider(()),
                FakeBackgroundModel(),
            )

            output = fixture.output_dir / "portrait_final.jpg"
            self.assertEqual(summary.processed_background_only, 1)
            self.assertEqual(summary.processed_lower_lip, 0)
            with Image.open(output) as cleaned:
                self.assertEqual(cleaned.size, (20, 30))
                pixel = cast(tuple[int, int, int], cleaned.convert("RGB").getpixel((0, 0)))
                self.assertTrue(all(channel >= 220 for channel in pixel))
        finally:
            import shutil

            shutil.rmtree(fixture.root)

    def test_process_batch_removes_detached_edge_artifact_from_final_cutout(self) -> None:
        fixture = make_fixture()
        try:
            summary = final.process_batch(
                FinalBatchConfig(
                    input_dir=fixture.input_dir,
                    output_dir=fixture.output_dir,
                    output_format=OutputFormat.PNG,
                ),
                FakeLandmarkProvider(()),
                DetachedEdgeArtifactBackgroundModel(),
            )

            output = fixture.output_dir / "portrait_final.png"
            self.assertEqual(summary.processed_background_only, 1)
            with Image.open(output) as cleaned:
                pixel = cast(tuple[int, int, int], cleaned.convert("RGB").getpixel((1, 1)))
                self.assertEqual(pixel, (255, 255, 255))
        finally:
            import shutil

            shutil.rmtree(fixture.root)

    def test_process_batch_preserves_connected_edge_detail_from_final_cutout(self) -> None:
        fixture = make_fixture()
        try:
            summary = final.process_batch(
                FinalBatchConfig(
                    input_dir=fixture.input_dir,
                    output_dir=fixture.output_dir,
                    output_format=OutputFormat.PNG,
                ),
                FakeLandmarkProvider(()),
                ConnectedEdgeDetailBackgroundModel(),
            )

            output = fixture.output_dir / "portrait_final.png"
            self.assertEqual(summary.processed_background_only, 1)
            with Image.open(output) as cleaned:
                pixel = cast(tuple[int, int, int], cleaned.convert("RGB").getpixel((1, 6)))
                self.assertLess(max(pixel), 32)
        finally:
            import shutil

            shutil.rmtree(fixture.root)

    def test_process_batch_never_overwrites_input_collision_even_when_overwrite_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "portrait.jpg"
            protected = root / "portrait_final.jpg"
            Image.new("RGB", (20, 30), "blue").save(source)
            Image.new("RGB", (20, 30), "red").save(protected)
            protected_before = protected.read_bytes()

            summary = final.process_batch(
                FinalBatchConfig(input_dir=root, output_dir=root, overwrite_output=True),
                FakeLandmarkProvider((make_face(),)),
                FakeBackgroundModel(),
            )

            self.assertEqual(summary.skipped_protected_input, 1)
            self.assertEqual(protected.read_bytes(), protected_before)


if __name__ == "__main__":
    _ = unittest.main()
