# TotalSegmentator liver_vessels (`totalseg_vessels`)

TotalSegmentator task `liver_vessels`, run through the command line with multilabel output.

## Source
- Paper: Wasserthal et al., TotalSegmentator: robust segmentation of 104 anatomical structures in CT images, Radiology: AI, 2023
- Code repository: https://github.com/wasserth/TotalSegmentator
- License: see the repository; some tasks require a license key (a free academic key exists)
- Version or commit used: recorded automatically in `inference/run_info.json` (`model_software`)

## Weights
- Downloaded with `python models/totalseg_vessels/setup_weights.py`
- Stored in `models/totalseg_vessels/weights/` (git-ignored) through the environment variable TOTALSEG_HOME_DIR

## Input and output
- Input: the CT NIfTI as is; TotalSegmentator resamples and normalizes internally
- Output: multilabel NIfTI in `results/<dataset>/ct_only/inference/raw/<patient>_<phase>.nii.gz`

## Label mapping
- Scored as tumor: label 2 = liver tumor (label 1 = liver vessels is saved in raw/ but not scored)
- The binary mask is saved as `predictions/<patient>_<phase>.nii.gz`

## Supported input modes
- `ct_only` only (the task accepts no liver mask and no bounding box)

## Hardware and runtime notes
- GPU recommended; the runner kills a case after config.INFERENCE_TIMEOUT_S
- Case (waw_tace, 79, phase 1) is excluded because it hung in earlier runs (`KNOWN_HANGS` in common/totalseg_cli.py)

## Commands
```
python models/totalseg_vessels/setup_weights.py
python scripts/run_inference.py  --model totalseg_vessels --dataset waw_tace --mode ct_only
python scripts/run_evaluation.py --model totalseg_vessels --dataset waw_tace --mode ct_only
```
