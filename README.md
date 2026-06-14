# Batch Remove Product Backgrounds Skill

Codex skill for local batch photo editing without paid APIs or cloud uploads.

## Features

- Remove product photo backgrounds and flatten results onto white.
- Crop portrait/person photos from just below the lower lip to the bottom edge.
- Create one final output that combines below-lip crop, local background removal, and a white background.
- Preserve original input photos.

## Install

Copy or clone this folder into one of these locations:

```bash
~/.codex/skills/batch-remove-product-backgrounds
```

or, for a project-local skill:

```bash
PROJECT_ROOT/.codex/skills/batch-remove-product-backgrounds
```

Then restart Codex, or start a new Codex session, so the skill list refreshes.

## Usage

Run commands from this folder.

Product background removal:

```bash
uv run scripts/batch_product_backgrounds.py INPUT_DIR OUTPUT_DIR --overwrite-output
```

Portrait below-lower-lip crop:

```bash
uv run scripts/batch_portrait_lip_crop.py INPUT_DIR OUTPUT_DIR --model-path /path/to/face_landmarker.task --overwrite-output
```

Combined final output:

```bash
uv run scripts/batch_final_photo_cleanup.py INPUT_DIR OUTPUT_DIR --model-path /path/to/face_landmarker.task --overwrite-output
```

Useful options:

- `--recursive` includes nested folders.
- `--output-format png` saves PNG instead of JPG.
- `--quality 95` controls JPG quality.
- `--overwrite-output` replaces existing generated outputs.

## Model Asset

The portrait crop and final cleanup workflows require a local MediaPipe Face Landmarker model file named `face_landmarker.task`.

Do not commit that model file to this repository. Download it locally and pass the path with `--model-path`.

See:

- `references/local-portrait-lip-crop.md`
- `references/local-final-photo-cleanup.md`

## Notes

- Originals are never overwritten.
- The scripts are local-first and do not use paid background-removal APIs.
- Difficult edges, hair, shadows, reflective surfaces, and transparent objects may still need manual review.
