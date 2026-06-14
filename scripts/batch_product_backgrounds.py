#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "pillow>=10.0",
#     "rich>=13.0",
#     "typer>=0.12",
#     "withoutbg>=1.0.3,<2",
# ]
# ///

# ─── How to run ───
# 1. Install uv (if not installed):
#      curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Run directly (no venv, no pip install needed):
#      uv run batch_product_backgrounds.py INPUT_DIR OUTPUT_DIR
# 3. Or make executable and run:
#      chmod +x batch_product_backgrounds.py && ./batch_product_backgrounds.py INPUT_DIR OUTPUT_DIR
# ──────────────────

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique
from pathlib import Path
from typing import TYPE_CHECKING, Final, Iterable, Protocol, TypeAlias, assert_never

if TYPE_CHECKING:
    from PIL.Image import Image as PilImage

RgbPixel: TypeAlias = tuple[int, int, int]
RgbaPixel: TypeAlias = tuple[int, int, int, int]

SUPPORTED_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
)
WHITE: Final[RgbPixel] = (255, 255, 255)
NON_BACKGROUND_CHANNEL_THRESHOLD: Final[int] = 245
MAX_EDGE_ARTIFACT_AREA_RATIO: Final[float] = 0.006
ARTIFACT_SEARCH_MARGIN_RATIO: Final[float] = 0.08


@unique
class OutputFormat(StrEnum):
    JPG = "jpg"
    PNG = "png"


class BackgroundRemovalModel(Protocol):
    def remove_background(self, image_path: str) -> PilImage: ...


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
class BatchConfig:
    input_dir: Path
    output_dir: Path
    output_format: OutputFormat = OutputFormat.JPG
    recursive: bool = False
    overwrite_output: bool = False
    quality: int = 95


@dataclass(frozen=True, slots=True)
class ProcessingSummary:
    processed: int
    skipped_existing: int
    output_dir: Path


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
    return output_root / relative.parent / f"{source_path.stem}_white{output_extension(output_format)}"


def output_extension(output_format: OutputFormat) -> str:
    match output_format:
        case OutputFormat.JPG:
            return ".jpg"
        case OutputFormat.PNG:
            return ".png"
        case unreachable:
            assert_never(unreachable)


def composite_pixel_on_white(pixel: RgbaPixel, background: RgbPixel = WHITE) -> RgbPixel:
    red, green, blue, alpha = pixel
    return (
        composite_channel(red, alpha, background[0]),
        composite_channel(green, alpha, background[1]),
        composite_channel(blue, alpha, background[2]),
    )


def composite_channel(foreground: int, alpha: int, background: int) -> int:
    return (foreground * alpha + background * (255 - alpha)) // 255


def flatten_cutout_on_white(cutout: PilImage, background: RgbPixel = WHITE) -> PilImage:
    from PIL import Image

    rgba_cutout = cutout.convert("RGBA")
    white_canvas = Image.new("RGBA", rgba_cutout.size, (*background, 255))
    white_canvas.alpha_composite(rgba_cutout)
    return white_canvas.convert("RGB")


def is_non_background_pixel(
    pixel: RgbPixel,
    channel_threshold: int = NON_BACKGROUND_CHANNEL_THRESHOLD,
) -> bool:
    return any(channel < channel_threshold for channel in pixel)


def remove_detached_edge_artifacts(
    image: PilImage,
    background: RgbPixel = WHITE,
) -> PilImage:
    rgb_image = image.convert("RGB")
    width, height = rgb_image.size
    if width == 0 or height == 0:
        return rgb_image

    pixels = rgb_image.load()
    visited = bytearray(width * height)
    max_artifact_area = max(64, int(width * height * MAX_EDGE_ARTIFACT_AREA_RATIO))
    margin_x = max(1, int(width * ARTIFACT_SEARCH_MARGIN_RATIO))
    margin_y = max(1, int(height * ARTIFACT_SEARCH_MARGIN_RATIO))

    def pixel_index(x: int, y: int) -> int:
        return y * width + x

    def scan_component(start_x: int, start_y: int) -> tuple[int, list[tuple[int, int]]]:
        stack = [(start_x, start_y)]
        component: list[tuple[int, int]] = []
        area = 0
        while stack:
            x, y = stack.pop()
            index = pixel_index(x, y)
            if visited[index] or not is_non_background_pixel(pixels[x, y]):
                continue
            visited[index] = 1
            area += 1
            if len(component) <= max_artifact_area:
                component.append((x, y))
            if x > 0:
                stack.append((x - 1, y))
            if x + 1 < width:
                stack.append((x + 1, y))
            if y > 0:
                stack.append((x, y - 1))
            if y + 1 < height:
                stack.append((x, y + 1))
        return area, component

    def iter_outer_margin_points() -> Iterable[tuple[int, int]]:
        for y in range(margin_y):
            for x in range(width):
                yield x, y
        for y in range(max(margin_y, height - margin_y), height):
            for x in range(width):
                yield x, y
        for y in range(margin_y, max(margin_y, height - margin_y)):
            for x in range(margin_x):
                yield x, y
            for x in range(max(margin_x, width - margin_x), width):
                yield x, y

    for x, y in iter_outer_margin_points():
        index = pixel_index(x, y)
        if visited[index] or not is_non_background_pixel(pixels[x, y]):
            continue
        area, component = scan_component(x, y)
        if area <= max_artifact_area:
            for artifact_x, artifact_y in component:
                pixels[artifact_x, artifact_y] = background

    return rgb_image


def load_background_removal_model() -> BackgroundRemovalModel:
    from withoutbg import WithoutBG

    return WithoutBG.opensource()


def save_white_background_image(
    model: BackgroundRemovalModel,
    source_path: Path,
    output_path: Path,
    output_format: OutputFormat,
    quality: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cutout = model.remove_background(str(source_path))
    white_image = remove_detached_edge_artifacts(flatten_cutout_on_white(cutout))
    match output_format:
        case OutputFormat.JPG:
            white_image.save(output_path, format="JPEG", quality=quality, optimize=True)
        case OutputFormat.PNG:
            white_image.save(output_path, format="PNG", optimize=True)
        case unreachable:
            assert_never(unreachable)


def process_batch(config: BatchConfig) -> ProcessingSummary:
    validate_quality(config.quality)
    images = discover_images(config.input_dir, recursive=config.recursive)
    if not images:
        raise NoImagesFoundError(input_dir=config.input_dir)

    model = load_background_removal_model()
    processed = 0
    skipped_existing = 0
    for image_path in images:
        output_path = build_output_path(
            image_path,
            config.input_dir,
            config.output_dir,
            config.output_format,
        )
        if output_path.exists() and not config.overwrite_output:
            skipped_existing += 1
            continue
        save_white_background_image(model, image_path, output_path, config.output_format, config.quality)
        processed += 1

    return ProcessingSummary(
        processed=processed,
        skipped_existing=skipped_existing,
        output_dir=config.output_dir,
    )


def cli(
    input_dir: Path,
    output_dir: Path,
    output_format: str = "jpg",
    recursive: bool = False,
    overwrite_output: bool = False,
    quality: int = 95,
) -> None:
    from rich.console import Console
    import typer

    console = Console()
    try:
        config = BatchConfig(
            input_dir=input_dir,
            output_dir=output_dir,
            output_format=parse_output_format(output_format),
            recursive=recursive,
            overwrite_output=overwrite_output,
            quality=quality,
        )
        summary = process_batch(config)
    except ScriptError as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        "[green]complete[/green] "
        f"processed={summary.processed} "
        f"skipped_existing={summary.skipped_existing} "
        f"output_dir={summary.output_dir}"
    )


def main() -> None:
    import typer

    typer.run(cli)


if __name__ == "__main__":
    main()
