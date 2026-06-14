---
name: batch-remove-product-backgrounds
description: "Batch local photo editing for ecommerce/product background removal, portrait below-lower-lip cropping, or one combined final output with below-lip crop + background removal + white background. Use when Codex needs to process a folder of product/person images locally without paid APIs, cloud upload, GUI watching, or original overwrites."
---

# Batch Local Photo Editing

## Overview

Use this skill to run local, free/open-source batch workflows for photo folders without modifying originals:

- product photos: remove backgrounds and flatten onto white,
- portrait photos: crop each image from just below the detected lower lip through the bottom edge,
- final ecommerce/person outputs: combine below-lower-lip crop, local background removal, and white background into one `_final` file per input.

## Workflow

### Product White-Background Mode

1. Confirm the input folder and output folder.
2. Confirm the user still wants local-only processing and no paid API/cloud upload.
3. Use `scripts/batch_product_backgrounds.py` for folder processing.
4. Save outputs as `<original_stem>_white.jpg` by default in the output folder.
5. Report processed and skipped counts, and call out any files that need manual retouching.

### Portrait Below-Lower-Lip Crop Mode

1. Confirm the input folder, output folder, and local `face_landmarker.task` model path.
2. Confirm local-only processing: no paid API, no cloud upload, no GUI/watch mode.
3. Read `references/local-portrait-lip-crop.md` for model setup or troubleshooting.
4. Use `scripts/batch_portrait_lip_crop.py` for folder processing.
5. Save cropped outputs as `<original_stem>_lipcrop.jpg` by default in the output folder.
6. Keep the full image width, crop from just below the lower lip downward, use the face/chin fallback only when lower-lip landmarks are unreliable, and skip ambiguous or unreliable photos unless the user explicitly needs already face-cropped/detail shots preserved with `--copy-unreliable`.
7. Report processed and skipped counts only; do not create CSV/JSON report files unless the user later asks for reports.

### Final Crop + Background + White Mode

1. Confirm the input folder, output folder, and local `face_landmarker.task` model path.
2. Confirm local-only processing: no paid API, no cloud upload, no GUI/watch mode.
3. Read `references/local-final-photo-cleanup.md` for final-mode ordering, detail-shot policy, and validation.
4. Use `scripts/batch_final_photo_cleanup.py` for folder processing.
5. Save one final output per input as `<original_stem>_final.jpg` by default.
6. Use the chosen order: detect crop line on the original, run local background removal, crop the cutout when reliable, then flatten onto white.
7. For face-less/detail shots, do not crop; save a full-frame background-removed white output and count it as `processed_background_only`.
8. Report summary counts only; do not create separate crop/background outputs or CSV/JSON report files unless the user later asks for reports.

## Hard Constraints

- Do not use paid background-removal APIs.
- Do not upload product or portrait photos to a cloud/SaaS editor.
- Do not run a watch daemon or long-running server for the first version.
- Do not overwrite original input photos.
- Do not promise manual retouching quality for hard edges, reflections, hair, shadows, or transparent objects.
- For portrait crop mode, do not retouch faces/skin and do not horizontally reframe; preserve full width.
- Free local dependency/model installation is allowed when needed.

## Quick Start

From the skill folder:

```bash
uv run scripts/batch_product_backgrounds.py /path/to/input-photos /path/to/output-photos
```

For below-lower-lip portrait crops:

```bash
uv run scripts/batch_portrait_lip_crop.py /path/to/input-photos /path/to/output-photos --model-path /path/to/face_landmarker.task
```

For one combined final output with below-lip crop, background removal, and white background:

```bash
uv run scripts/batch_final_photo_cleanup.py /path/to/input-photos /path/to/output-photos --model-path /path/to/face_landmarker.task
```

Useful options:

- `--recursive` to include nested folders.
- `--output-format png` to save PNGs instead of JPGs.
- `--overwrite-output` to intentionally replace existing output files.
- `--quality 95` to control JPG quality.
- `--copy-unreliable` for portrait crop mode when face-less/detail shots should still be saved unchanged as `_lipcrop` outputs.

## Resource Loading

Read `references/local-withoutbg.md` when:

- installing/troubleshooting the local background-removal dependency,
- changing the background-removal backend,
- explaining first-run model downloads or local backend behavior,
- considering server/watch/API modes.

Read `references/local-portrait-lip-crop.md` when:

- setting up the local MediaPipe Face Landmarker model,
- troubleshooting skipped portrait crops,
- explaining lower-lip versus face/chin fallback behavior,
- validating that portrait mode stays local-only and cropped-files-only.

Read `references/local-final-photo-cleanup.md` when:

- the user wants one final file with both crop and background removal applied,
- comparing crop-first versus background-first order,
- preserving detail/no-face photos without wrong crops,
- validating `_final` outputs in a real folder.

## Validation

Before claiming success on a real product-background batch, verify:

- input photos still exist unchanged,
- output folder contains `_white` files,
- output backgrounds are white,
- skipped files are explained when outputs already existed,
- low-quality cutouts are reported as needing manual review rather than silently promised as finished.

Before claiming success on a real portrait crop batch, verify:

- input photos still exist unchanged,
- output folder contains `_lipcrop` files for reliable detections and any explicitly preserved `--copy-unreliable` detail shots,
- each output preserves full width and starts below the lower lip or documented face/chin fallback,
- skipped or copied photos are explained as existing output, protected input collision, no face, ambiguous faces, low confidence, missing landmarks, invalid crop, or explicitly preserved unreliable/detail shots,
- no CSV/JSON report files were created unless explicitly requested.

Before claiming success on a real final crop/background batch, verify:

- input photos still exist unchanged,
- output folder contains `_final` files only for final deliverables,
- model photos have one combined result with below-lower-lip crop, background removed, and white RGB background,
- face-less/detail shots are not wrongly cropped and are handled as full-frame background-only final outputs,
- no separate `_white` or `_lipcrop` intermediates are required for the final deliverable,
- no CSV/JSON report files were created unless explicitly requested.
