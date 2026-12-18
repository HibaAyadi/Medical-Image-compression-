# Adding a model

Follow the steps in order. The rules are in AGENTS.md.

1. Branch: `git checkout dev && git pull && git checkout -b model/<key>`.
2. Scaffold: `python scripts/new_model.py --key <key> --name "<display name>" --modes ct_only`
   (modes: any of `ct_only`, `auto_liver_mask`, `gt_liver_mask`, `gt_tumor_bbox`).
3. `models/<key>/setup_weights.py`: download the weights into `models/<key>/weights/`. Run it once.
4. `models/<key>/model.py`:
   - `load(device)`: load the checkpoint once (optional).
   - `predict(case, inputs, raw_dir, device, log_path)` must return a boolean array with the shape of the CT.
     `case.ct_path` is the CT. `inputs.liver_mask` (bool array) is set for the two liver modes;
     `inputs.tumor_boxes` is a list of `(x0, x1, y0, y1, z0, z1)` voxel boxes for `gt_tumor_bbox`.
     Keep the model-native output in `raw_dir`, write the tool log to `log_path`.
   - Convert multilabel output to tumor only here, and document the label ids in the README.
   - If the model resamples internally, resample the output back to the CT grid before returning.
   - `software_info()`: return checkpoint name, version, patch size or similar.
5. `models/<key>/README.md`: fill every section.
6. Check: `python scripts/check_structure.py`.
7. Smoke test on two cases (inference then evaluation, see AGENTS.md), look at `inference_log.csv`
   (status ok, seconds, GPU) and `validation/analysis_pairs.csv`.
8. Full run, per dataset and mode:
   `run_inference.py`, `run_evaluation.py`, then `report.py`, `margin_study.py`, `visualize_samples.py`.
9. Commit and push: `git add models/<key> requirements.txt && git commit -m "model(<key>): ..." && git push -u origin model/<key>`.

Common mistakes that the checker or a reviewer will reject: metric code in the model, a result written outside
`results/`, ground truth read inside `predict`, a model declared `ct_only` that uses a liver mask,
leftover `TODO(model)`, a prediction on a different grid than the CT.
