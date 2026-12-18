# Rules for AI agents and contributors

Read this file completely before changing anything. Violating a rule makes the results incomparable.
After every change run `python scripts/check_structure.py` and `pytest tests -q`; both must pass.

## Absolute rules
1. A new model is ONE new folder `models/<key>/` created with `python scripts/new_model.py`. No other file is edited,
   except `config.py` when a dataset needs a new constant (not the case for models).
2. Never write metric or evaluation code in a model folder or in a script. Dice, IoU, distances, lesion analysis,
   margins and aggregation exist only in `evaluation/`. Reuse them. `check_structure.py` rejects functions named
   dice, iou, hausdorff, surface distance or jaccard outside `evaluation/`.
3. Never hard-code a path, a threshold, a margin, a CT window or a label id outside `config.py`, the model's own
   `model.py` (label ids of that model), or `common/paths.py`. No absolute paths in code.
4. Never change the output layout. Results go to `models/<key>/results/<dataset>/<input_mode>/{inference,validation}/`
   and are built only through `common/paths.py::RunPaths`.
5. The adapter returns a boolean tumor mask on the CT grid. The runner saves it as
   `predictions/<patient_id>_<phase>.nii.gz`. The adapter never writes to `predictions/`.
6. Declare the input modes honestly in `supported_modes` (`ct_only`, `auto_liver_mask`, `gt_liver_mask`,
   `gt_tumor_bbox`). If a model uses a liver mask or a box, it must read it from `inputs`, never load ground truth itself.
   A model that receives ground-truth information is assisted and must not be reported as automatic.
7. Never copy code between model folders. Shared helpers go to `common/` (and only if two models use them).
8. Never commit weights, data or results. Do not edit `.gitignore` to allow them.
9. Do not rename, delete or reformat existing files that you were not asked to change.
10. Do not invent facts in the model card. If a field is unknown, write `unknown` and say so in your answer.

## Required deliverables for a new model
- `models/<key>/README.md` with every section of the template filled (Source, Weights, Input and output, Label mapping,
  Supported input modes, Hardware and runtime notes, Commands). No `TODO(model)` left.
- `models/<key>/model.py` with `class Model(BaseModel)`: `key` equal to the folder name, `display_name`,
  `supported_modes`, `load()` if weights must be loaded once, `predict()`, `software_info()` (checkpoint, version).
- `models/<key>/setup_weights.py` that downloads or verifies weights into `models/<key>/weights/` and can run twice.
- `models/<key>/weights/.gitkeep`.
- Dependencies of the model added to `requirements.txt` as a commented optional line.
- A smoke test on 2 cases: `python scripts/run_inference.py --model <key> --dataset waw_tace --mode <mode> --limit 2`
  followed by `python scripts/run_evaluation.py --model <key> --dataset waw_tace --mode <mode> --limit 2`.
- Report to the user: files created, modes supported, label mapping, seconds per case on the smoke test, open questions.

## Naming
- Model key: lowercase snake case, family first (`nnunet_liver`, `medsam_box`, `totalseg_lesions`).
- Branch: `model/<key>`. Commit message: `model(<key>): <what>`.
- Input mode folder names are exactly the keys of `common/modes.py::MODES`.

## When something does not fit
If the model needs an input the framework does not provide (for example text prompts or several boxes per lesion),
stop and ask the user. Do not work around the interface and do not modify `common/` or `evaluation/` silently.
