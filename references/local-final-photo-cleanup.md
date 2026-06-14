# Local Final Photo Cleanup

Use this reference when one output must combine portrait below-lower-lip cropping with local background removal and a white background.

## Preferred order

Run the final pipeline in this order:

1. Detect the lower-lip crop line from the original image.
2. Remove the background with local `WithoutBG.opensource()`.
3. Apply the optional vertical crop to the cutout.
4. Flatten the result onto a white RGB background and remove detached edge artifacts.
5. Save `<original_stem>_final.jpg` by default.

This keeps the full image available for local segmentation before pixels are cropped away, avoids adding non-white background after the crop, removes detached background-removal slivers, and guarantees the final JPG has no alpha channel. Edge cleanup should preserve details connected to the subject rather than erase them as isolated artifacts.

## Run command

From this skill folder:

```bash
uv run scripts/batch_final_photo_cleanup.py /path/to/input-photos /path/to/output-photos \
  --model-path /path/to/models/face_landmarker.task
```

Useful options:

- `--recursive` includes nested folders.
- `--output-format png` writes `_final.png`; default is `_final.jpg`.
- `--overwrite-output` replaces existing final outputs only, never original inputs.
- `--quality 95` controls JPG quality.
- `--max-faces 2` allows ambiguous multi-person photos to be skipped from cropping.
- `--min-detection-confidence 0.5` sets MediaPipe detection thresholds.
- `--lip-margin-ratio 0.008` controls the small downward margin below the lower lip.

## Detail-shot policy

If no reliable single face or lip line is available, the final mode does not invent a crop. It still runs local background removal and white-background flattening on the full frame, then counts the file as `processed_background_only`.

Expected background-only cases include:

- no face,
- low confidence,
- ambiguous faces,
- missing landmarks,
- invalid crop,
- implausible pose-mouth fallback.

## Validation checklist

Before claiming a real final batch is done:

1. Confirm original input files still exist unchanged.
2. Confirm output files use the `_final` suffix.
3. Confirm outputs are in the requested output folder.
4. Confirm final JPG files are RGB, flattened onto white, and contain no alpha channel.
5. Spot-check representative model photos for below-lower-lip crops.
6. Spot-check detail/no-face photos for full-frame background-only handling.
7. Confirm no CSV/JSON reports were created unless explicitly requested.
