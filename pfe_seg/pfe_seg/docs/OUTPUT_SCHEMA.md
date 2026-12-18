# Data contracts

## 1. data/<dataset>/manifest.csv (built by the dataset notebook, read by every script)

One row per patient-phase pair. CT and masks are NIfTI files on the same voxel grid (same shape and affine).
Paths are relative to `data/<dataset>/` or absolute.

| column | required | meaning |
|---|---|---|
| `patient_id` | yes | string, unique with `phase` |
| `phase` | yes | integer code: 0 native, 1 arterial, 2 portal venous, 3 delayed (`config.PHASE_NAMES`) |
| `ct_path` | yes | CT volume (HU) |
| `tumor_mask_paths` | yes | one or several binary tumor masks separated by `\|`; their union is the ground truth |
| `tumor_class` | yes | tumor type, must be listed in `config.DATASETS[<dataset>]["tumor_classes"]` |
| `liver_gt_path` | no | ground-truth liver mask (binary); empty if the dataset has none. Enables mode `gt_liver_mask` |
| `liver_auto_path` | no | automatically generated liver mask (label `liver_label_auto` in config for multilabel files). Enables mode `auto_liver_mask` |
| `liver_auto_generator` | no | name and version of the tool that produced `liver_auto_path` |

Validate with `common.cases.validate_manifest("<dataset>", check_shapes=True)` (the notebooks do it).

## 2. inference/inference_log.csv (one row per case, written by the inference loop)

`dataset, model, input_mode, autonomy, patient_id, phase, status, phase_name, tumor_class, error, seconds_inference,
seconds_total, device, gpu_name, gpu_peak_mem_mb, gpu_baseline_mem_mb, gpu_util_mean_pct, hostname, timestamp_utc,
source, prediction_path`

- `status`: `ok`, `failed`, `skipped_missing_input` (mode needs an input the dataset lacks), `excluded` (known hang)
- `seconds_inference`: wall time of `model.predict` only. `seconds_total`: whole case including reading inputs and saving
- `gpu_peak_mem_mb`: highest memory in use on the GPU during the case (whole device, from nvidia-smi); `gpu_baseline_mem_mb`
  is the memory in use before the case; the model's own use is approximately the difference
- `source`: `run` (this repository) or `legacy_colab` (imported, no per-instance GPU data)
- `inference/run_info.json` holds one entry per run: hardware (CPU, RAM, GPU, driver, CUDA, torch), git commit,
  model versions, model load time, bounding box padding, mean time of the run

## 3. validation/analysis_pairs.csv (one row per patient-phase pair)

Context: `dataset, model, input_mode, autonomy, patient_id, phase, phase_name, tumor_class, error, liver_ref_source`
Image: `orientation, spacing_x, spacing_y, slice_mm, liver_ml, liver_hu_median, liver_hu_mean`
Overlap: `gt_voxels, pred_voxels, gt_ml, pred_ml, tp_voxels, fp_voxels, fn_voxels, dice, iou, recall, precision`
Where the errors are: `gt_voxels_in_liver, pred_voxels_in_liver, fn_in_liver, fn_outside_liver`
Lesions: `n_gt_lesions, n_lesions_missed, n_lesions_poor, n_lesions_good, n_pred_components, n_fp_components,
fp_voxels_in_fp_components, fp_voxels_in_tp_components`
Margin cost: `roi_ml_at_<m>mm` = volume of the prediction dilated by m mm, for m in `config.MARGIN_GRID_MM`;
`required_margin_all_lesions_mm` = margin that covers every lesion of the pair (capped at `config.MARGIN_MAX_MM`)
Compute (joined from the inference log): `seconds_inference, seconds_total, device, gpu_name, gpu_peak_mem_mb, gpu_util_mean_pct`

## 4. validation/analysis_lesions.csv (one row per ground-truth lesion)

Context columns as above plus `lesion_id` (1 = largest lesion of the pair).
Size: `voxels, volume_ml, equiv_diameter_mm, size_bin`
Detection: `covered_voxels, lesion_recall, detected_any, detected_good, status` (missed: no voxel covered;
poor: recall below `config.GOOD_RECALL`; good: otherwise)
Location: `frac_in_liver, location_category` (inside, partial, outside, unknown), `cen_i, cen_j, cen_k` (voxel centroid),
`world_x, world_y, world_z` (RAS+ mm), `pos_x, pos_y, pos_z` (position inside the liver bounding box, 0 to 1:
x patient left to right, y posterior to anterior, z inferior to superior), `signed_mean_mm, signed_min_mm, signed_max_mm`
(distance to the liver surface, negative inside)
Contrast: `lesion_hu_mean, lesion_hu_std, delta_hu` (lesion mean minus liver median HU)
Distance to the prediction: `dist_min_mm, dist_p50_mm, dist_p90_mm, dist_p95_mm, dist_max_mm, margin_capped`;
`dist_max_mm` is the margin that covers the whole lesion. `cov_at_<m>mm` = fraction of lesion voxels covered at margin m.

## 5. validation/analysis_components.csv (one row per predicted connected component)

Context columns, `comp_id`, size (`voxels, volume_ml, equiv_diameter_mm, size_bin`), `kind` (TP overlaps ground truth,
FP does not), `overlap_gt_voxels, frac_in_gt`, location columns as in the lesion table.

## 6. validation/reports/ and comparisons/

`overall, by_phase, by_tumor_class, by_tumor_class_phase, by_size, by_location, by_size_location, by_phase_size,
by_class_size, lesion_status, compute` (csv). `compute.csv` has one row per hardware and an `ALL (whole dataset)` row
with the average time per instance. `comparisons/<dataset>/model_comparison.csv` has one row per model and input mode.
