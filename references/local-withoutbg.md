# Local `withoutbg` Notes

Load this reference when implementing, troubleshooting, or changing the local background-removal backend for this skill.

## Recommended Backend

Use `withoutbg` local open-source mode through the bundled script. Do not use its cloud/API mode unless the user explicitly changes the scope.

Source-backed facts as of 2026-06-10:

- withoutBG documentation says the open-source local mode runs entirely on the user's machine, needs no API key, has unlimited processing, runs offline, and uses the OSS model: https://withoutbg.com/documentation/integrations/python-sdk
- withoutBG documentation shows local usage with `WithoutBG.opensource()` and `model.remove_background("input.jpg")`: https://withoutbg.com/documentation/integrations/python-sdk
- withoutBG documentation describes batch processing helpers and a local model download of about 320 MB: https://withoutbg.com/documentation/integrations/python-sdk
- PyPI lists `withoutbg` 1.0.3, released 2026-04-13, with Python `>=3.9`, Apache-2.0 license, and local/cloud background-removal options: https://pypi.org/project/withoutbg/
- QA on this Intel macOS workspace confirmed `uv run --python 3.12 --with withoutbg python -c 'from withoutbg import WithoutBG'` imports successfully.

## Rejected Backend

`rembg` was considered first because its upstream docs support CLI/library and folder processing. It was rejected as the default for this workspace after isolated `uv run --script` QA failed building `llvmlite`, which `rembg` pulls through `pymatting -> numba -> llvmlite`, due missing LLVM on Intel macOS.

## Scope Locks

- Keep photos local.
- Preserve originals.
- Write outputs to a separate folder.
- Default to white-background ecommerce outputs.
- Use `WithoutBG.opensource()` only; do not use `WithoutBG.api(...)`, API keys, or Pro/cloud mode.
- In unified reports, `background_status=withoutbg_oss` means local cutout removal was used. `background_status=white_flatten_without_cutout` is only a fallback/review signal and must not be described as successful background removal.

## First-Run Caveats

The first real processing run can take longer because `uv` may need to install Python/dependencies and `withoutbg` may download local model files. That is allowed by the clarified requirement as long as processing remains local and free/open-source.
