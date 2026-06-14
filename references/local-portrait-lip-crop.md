# Local Portrait Below-Lower-Lip Crop

Use this reference for the portrait crop mode in `scripts/batch_portrait_lip_crop.py`.

## Local model setup

The script uses MediaPipe Face Landmarker locally. It does not upload photos. Download the model asset once and pass it with `--model-path`.

```bash
mkdir -p models
curl -L --fail -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
shasum -a 256 models/face_landmarker.task
```

Expected SHA-256 for the tested model asset:

```text
64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  models/face_landmarker.task
```

A model download contacts Google Cloud Storage, but photo processing remains local-only.

## Run the batch crop

From this skill folder:

```bash
uv run scripts/batch_portrait_lip_crop.py /path/to/input-photos /path/to/output-photos \
  --model-path /path/to/models/face_landmarker.task
```

Useful options:

- `--recursive` includes nested folders.
- `--output-format png` writes `_lipcrop.png`; default is `_lipcrop.jpg`.
- `--overwrite-output` replaces existing cropped outputs only, never original inputs.
- `--quality 95` controls JPG quality.
- `--max-faces 2` allows detection of more than one face so ambiguous multi-person photos can be skipped instead of guessed.
- `--min-detection-confidence 0.5` sets the MediaPipe detection/presence threshold.
- `--lip-margin-ratio 0.008` controls the small downward margin below the lower lip.
- `--copy-unreliable` saves face-less/detail shots unchanged as `_lipcrop` outputs when the user needs a complete output folder; use this only when those images are already below the lip line or are product detail crops.

## Crop behavior

- Output path is `<original_stem>_lipcrop.<ext>` inside the chosen output folder.
- Originals are never modified.
- If a generated output path would overwrite any discovered input photo, that output is skipped even when `--overwrite-output` is passed.
- The crop keeps full width: `left=0`, `right=image_width`.
- The preferred top edge is just below the detected lower lip.
- If lower-lip landmarks are missing, the script uses face/chin fallback landmarks.
- For full-body photos where Face Landmarker misses a small face, Pose mouth fallback is accepted only when the inferred mouth is in the upper portion of the image; implausibly low mouth guesses are treated as unreliable detail shots.
- If no reliable single face can be chosen, the image is skipped.
- If `--copy-unreliable` is passed, unreliable/no-face images are saved unchanged under the `_lipcrop` name instead of skipped, so detail shots remain in the output set without inventing a crop line.
- The MediaPipe adapter treats each detected face as accepted after the MediaPipe threshold and does not rank faces by a backend score; multiple detections are therefore skipped unless a future backend supplies meaningful ranking confidence.

## Skip reasons

The CLI summary reports counts for skipped photos. Treat these as expected safety behavior:

- `existing_output`: cropped output already exists and `--overwrite-output` was not passed.
- `protected_input`: generated output path would overwrite a discovered input photo.
- `no_face`: no face landmarks were detected.
- `low_confidence`: the selected face did not meet the configured minimum confidence.
- `ambiguous_faces`: more than one face was detected without a dominant primary face.
- `missing_landmarks`: neither lower-lip nor fallback landmarks were usable.
- `invalid_crop`: the computed crop would be empty or out of bounds.
- `copied_unreliable`: no reliable crop line was found, but `--copy-unreliable` preserved the original pixels under the output name.

## Validation checklist

Before claiming a real batch is done:

1. Confirm every original input photo still exists unchanged.
2. Confirm outputs are `_lipcrop` image files in the output folder.
3. Confirm no CSV/JSON report files were created unless the user explicitly requested reports.
4. Spot-check several outputs for full-width crops starting below the lower lip.
5. Explain skipped or copied photos using the CLI summary; do not silently promise a detected lower-lip crop for unreliable detections.
