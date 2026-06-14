from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


def load_script_module():
    script_path = Path(__file__).with_name("batch_product_backgrounds.py")
    spec = importlib.util.spec_from_file_location("batch_product_backgrounds", script_path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"could not load script at {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class BatchProductBackgroundsTest(unittest.TestCase):
    def test_discovers_supported_images_when_folder_has_mixed_files(self) -> None:
        module = load_script_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "b.txt").write_text("skip", encoding="utf-8")
            (root / "c.PNG").write_bytes(b"png")
            (root / "a.jpg").write_bytes(b"jpg")
            (root / "nested").mkdir()
            (root / "nested" / "d.webp").write_bytes(b"webp")

            found = module.discover_images(root, recursive=False)

        self.assertEqual([path.name for path in found], ["a.jpg", "c.PNG"])

    def test_builds_white_output_path_without_overwriting_original(self) -> None:
        module = load_script_module()
        input_root = Path("/shop/raw")
        output_root = Path("/shop/edited")
        source = input_root / "sku-01" / "front.jpeg"

        result = module.build_output_path(source, input_root, output_root, module.OutputFormat.JPG)

        self.assertEqual(result, output_root / "sku-01" / "front_white.jpg")

    def test_composites_half_alpha_pixel_over_white(self) -> None:
        module = load_script_module()

        result = module.composite_pixel_on_white((0, 0, 0, 128))

        self.assertEqual(result, (127, 127, 127))

    def test_removes_small_detached_edge_artifact(self) -> None:
        from PIL import Image

        module = load_script_module()
        image = Image.new("RGB", (20, 20), "white")
        pixels = image.load()
        for x in range(8, 12):
            for y in range(8, 12):
                pixels[x, y] = (0, 0, 0)
        for y in range(16, 20):
            pixels[19, y] = (0, 0, 0)

        result = module.remove_detached_edge_artifacts(image)

        self.assertEqual(result.getpixel((19, 18)), module.WHITE)
        self.assertEqual(result.getpixel((10, 10)), (0, 0, 0))

    def test_removes_small_detached_margin_artifact(self) -> None:
        from PIL import Image

        module = load_script_module()
        image = Image.new("RGB", (100, 100), "white")
        pixels = image.load()
        for x in range(40, 60):
            for y in range(40, 60):
                pixels[x, y] = (0, 0, 0)
        for x in range(93, 96):
            for y in range(90, 93):
                pixels[x, y] = (0, 0, 0)

        result = module.remove_detached_edge_artifacts(image)

        self.assertEqual(result.getpixel((94, 91)), module.WHITE)
        self.assertEqual(result.getpixel((50, 50)), (0, 0, 0))

    def test_preserves_large_subject_touching_edge(self) -> None:
        from PIL import Image

        module = load_script_module()
        image = Image.new("RGB", (20, 20), "white")
        pixels = image.load()
        for x in range(20):
            for y in range(10):
                pixels[x, y] = (0, 0, 0)

        result = module.remove_detached_edge_artifacts(image)

        self.assertEqual(result.getpixel((10, 0)), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
