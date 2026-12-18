# pfe_seg: comparison of liver tumor segmentation models on WAW-TACE and MCT-LTDiag

This repository runs several segmentation models on two multiphase liver CT datasets and evaluates all of them with
the same code. Every result records which input the model received (CT only, automatic liver mask, ground-truth liver
mask, or ground-truth tumor box), which hardware was used and how long each case took.

## 1. Architecture

```
pfe_seg/
  README.md  AGENTS.md  config.py  requirements.txt  .gitignore
  docs/
    ADDING_A_MODEL.md     step-by-step procedure for a new model
    OUTPUT_SCHEMA.md      every column of every table (manifest, logs, evaluation)
    AGENT_PROMPT.md       prompt to paste into an AI agent when asking it to add a model
  config.py               ALL paths, thresholds, margin grid, figure settings (nothing is hard-coded elsewhere)
  common/                 shared infrastructure (never model specific)
    cases.py                standard manifest and the Case object
    modes.py                the four input modes and the inputs they give to a model
    paths.py                the only place that builds result paths
    inference.py            the one inference loop (timing, GPU, status, resume)
    compute.py              hardware description and peak GPU memory per case
    base_model.py           interface every model adapter implements
    registry.py             finds models/<key>/model.py automatically
    lesions.py              lesion labelling (ids are defined once)
    totalseg_cli.py         TotalSegmentator command-line runner, shared by the totalseg_* models
  evaluation/             the only place with metric code
    metrics.py              Dice, IoU
    geometry.py             size bins, location category, signed distance to the liver surface
    margin.py               distance from ground-truth tumor to prediction (stored for the margin study)
    analyze_pair.py         per pair, per lesion, per predicted component analysis
    aggregate.py            all summary tables (phase, tumor class, size, location, compute)
  models/                 one folder per model
    _template/              copied by scripts/new_model.py
    totalseg_lesions/       README.md (model card), model.py (adapter), setup_weights.py,
    totalseg_vessels/       weights/ (git-ignored), results/ (git-ignored, see below)
  data/
    waw_tace/               dataset files + manifest.csv        (git-ignored)
    mct_ldiag/              dataset files + manifest.csv        (git-ignored)
  scripts/
    run_inference.py        model x dataset x mode -> predictions
    run_evaluation.py       predictions -> per pair / lesion / component tables
    report.py               summary tables and the model comparison table
    margin_study.py         optimal margin from the stored tables (no re-inference)
    visualize_samples.py    contact sheets of representative cases
    new_model.py            scaffold a model folder from the template
    check_structure.py      structure and duplication checker (run before every commit)
    import_legacy_totalseg.py   import the earlier Colab results
    download_mct_ldiag.py   resumable download of MCT-LTDiag
  notebooks/
    01_waw_tace_dataset.ipynb     investigate and preprocess WAW-TACE, build its manifest
    02_mct_ldiag_dataset.ipynb    investigate and preprocess MCT-LTDiag, build its manifest
  tests/                  end-to-end test on a synthetic dataset
  comparisons/            cross-model tables (git-ignored)
```

Results of one model always live in that model's folder:

```
models/<model>/results/<dataset>/<input_mode>/
    inference/    predictions/<patient>_<phase>.nii.gz   binary tumor mask on the CT grid
                  raw/       model-native outputs         logs/    tool logs
                  inference_log.csv                       one row per case: status, seconds, GPU, memory
                  run_info.json                           one entry per run: hardware, versions, git commit
    validation/   analysis_pairs.csv  analysis_lesions.csv  analysis_components.csv
                  reports/  margin/  figures/
```

Data flow: `manifest.csv` -> `run_inference.py` -> `predictions/` -> `run_evaluation.py` -> `analysis_*.csv`
-> `report.py`, `margin_study.py`, `visualize_samples.py`. Only the first arrow needs the model. Everything after
`run_evaluation.py` reads CSV files, so reports and the margin study can be repeated without any inference.

## 2. Input modes (automatic versus assisted)

| mode | autonomy | what the model receives |
|---|---|---|
| `ct_only` | automatic | the CT volume only |
| `auto_liver_mask` | automatic | CT + liver mask generated automatically (generator named in `liver_auto_generator`) |
| `gt_liver_mask` | assisted | CT + ground-truth liver mask |
| `gt_tumor_bbox` | assisted | CT + one manually provided box per ground-truth lesion (padding `config.BBOX_PADDING_MM`) |

The mode is part of the result path and a column (`input_mode`, `autonomy`) in every table, so runs with different
assistance are never mixed. A model declares which modes it supports. A case that lacks the required input
(for example no ground-truth liver mask in the dataset) is logged as `skipped_missing_input`, not as a failure.

## 3. Setup

```
git clone https://github.com/<user>/pfe_seg.git
cd pfe_seg
python -m venv venv_pfe && source venv_pfe/bin/activate
pip install torch            # match the cluster CUDA version first
pip install -r requirements.txt
```

Link the datasets (they stay outside git):

```
ln -s /home/jovyan/data/waw_tace_dataset            data/waw_tace       # adapt the source paths
ln -s "/home/jovyan/data/mct_ldiag dataset"         data/mct_ldiag
```

or set `PFE_DATA_WAW_TACE` / `PFE_DATA_MCT_LDIAG` to the folders. Then run the two notebooks, which build
`data/<dataset>/manifest.csv` (columns in docs/OUTPUT_SCHEMA.md). Check the installation:

```
python scripts/check_structure.py
pytest tests -q
```

## 4. Daily workflow

```
# 0. once per model: weights into models/<model>/weights/
python models/totalseg_lesions/setup_weights.py

# 1. inference (resumable; run it in the background on the cluster)
nohup python scripts/run_inference.py --model totalseg_lesions --dataset waw_tace --mode ct_only > inf.log 2>&1 &
python scripts/run_inference.py --model totalseg_lesions --dataset mct_ldiag --mode ct_only --limit 3    # quick test

# 2. evaluation of the stored predictions
python scripts/run_evaluation.py --model totalseg_lesions --dataset waw_tace --mode ct_only

# 3. tables, margin study, figures
python scripts/report.py        --dataset waw_tace --model totalseg_lesions totalseg_vessels --mode ct_only
python scripts/margin_study.py  --dataset waw_tace --model totalseg_lesions totalseg_vessels --mode ct_only
python scripts/visualize_samples.py --dataset waw_tace --model totalseg_lesions --mode ct_only
```

If earlier Colab results exist (WAW-TACE, TotalSegmentator):

```
python scripts/import_legacy_totalseg.py --legacy-dir <folder with the old csv and predictions> --model totalseg_lesions --dataset waw_tace
```

If a threshold in `config.py` changes (size bins, location thresholds, margin grid), recompute the tables with
`run_evaluation.py --force`; inference is not repeated.

## 5. What the evaluation stores

| analysis | where | key columns |
|---|---|---|
| per patient-phase pair | `analysis_pairs.csv` | dice, iou, recall, precision, fp/fn voxels, fn inside/outside liver, liver volume, dilated prediction volume per margin |
| phase | all tables | `phase`, `phase_name`; aggregated in `reports/by_phase.csv` |
| tumor class | all tables | `tumor_class`; `reports/by_tumor_class.csv`, `by_tumor_class_phase.csv` |
| lesion level | `analysis_lesions.csv` | volume, equivalent diameter, `size_bin`, recall, status (missed, poor, good), HU contrast |
| size | lesions, components | `equiv_diameter_mm`, `size_bin`; `reports/by_size.csv` |
| location | lesions, components | `frac_in_liver`, `location_category` (inside, partial, outside), signed distance to the liver surface, relative position in the liver box (`pos_x`, `pos_y`, `pos_z`); `reports/by_location.csv` |
| false positives | `analysis_components.csv` | one row per predicted component, kind TP or FP, size, location |
| compute | `inference_log.csv`, pairs table, `reports/compute.csv` | `seconds_inference`, `seconds_total`, `gpu_name`, `gpu_peak_mem_mb`, `gpu_util_mean_pct`; mean over the whole dataset per hardware |
| autonomy | every table | `input_mode`, `autonomy` |
| margin | lesions, pairs | distance of each lesion to the prediction, covered fraction at 12 margins, dilated volume at 12 margins |

Location uses the ground-truth liver mask when the dataset has one, otherwise the automatic liver mask
(`liver_ref_source` records which). Lesion ids are connected components (26-connectivity) ordered by size, largest first.

## 6. Margin study

A margin of m mm is the predicted tumor dilated by m mm (Euclidean distance between voxel centres). For every
ground-truth lesion the evaluation stores the distance of each voxel to the nearest predicted voxel. The margin that
covers a lesion completely is the largest of these distances. `margin_study.py` then reports, from the CSV files only:

- the percentage of lesions fully covered and the mean covered fraction at each margin
- the cost of the margin: dilated prediction volume divided by predicted volume and by liver volume
- the margin that covers 90, 95 and 99 percent of the lesions, overall and by size, location, phase and tumor class
- the margin that covers every lesion of a pair (`margin_required_per_pair.csv`)

Lesions farther than `config.MARGIN_MAX_MM` from any predicted voxel (typically completely missed lesions) are flagged
`margin_capped` and counted as not reachable by a margin.

## 7. Adding a model or a dataset

Model: follow docs/ADDING_A_MODEL.md, or give docs/AGENT_PROMPT.md to an AI agent. Short version:
`python scripts/new_model.py --key <key> --name "<name>" --modes ct_only`, fill the `TODO(model)` lines, run
`python scripts/check_structure.py`. No other file changes.

Dataset: add an entry to `DATASETS` in `config.py`, create `notebooks/NN_<dataset>_dataset.ipynb` that builds
`data/<dataset>/manifest.csv`, and run `python scripts/check_structure.py`.

## 8. Git workflow

First publication of this folder:

```
git init -b main
git add .
git commit -m "Initial repository structure"
git remote add origin https://github.com/<user>/pfe_seg.git
git push -u origin main
git checkout -b dev && git push -u origin dev
```

Branches: `main` (working, checked state), `dev` (integration), `model/<key>` (one new model),
`dataset/<name>` (one dataset), `feat/<topic>` and `fix/<topic>`.

```
git checkout dev && git pull                      # start from the current state
git checkout -b model/nnunet_liver                # one branch per new model
python scripts/new_model.py --key nnunet_liver --name "nnU-Net liver" --modes ct_only
# ... edit models/nnunet_liver ...
python scripts/check_structure.py && pytest tests -q
git add models/nnunet_liver
git commit -m "model(nnunet_liver): adapter, model card, weights setup"
git push -u origin model/nnunet_liver             # then open a pull request into dev
git checkout main && git merge --no-ff dev        # when dev is checked
git tag -a results-v1 -m "results frozen for the report" && git push origin results-v1
```

Retrieve the code on another machine: `git clone` (first time) or `git pull`. Weights, data and results are not in git:
copy results with `rsync -av <cluster>:path/to/pfe_seg/models/<model>/results/ ./results_copy/`.
Never commit files from `data/`, `models/*/weights/`, `models/*/results/` (the `.gitignore` blocks them).

## 9. References

- TotalSegmentator: https://github.com/wasserth/TotalSegmentator
- MCT-LTDiag dataset: Harvard Dataverse, doi:10.7910/DVN/S3RW15
