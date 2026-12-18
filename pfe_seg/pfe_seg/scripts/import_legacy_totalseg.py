#!/usr/bin/env python
"""One-time import of the earlier Colab TotalSegmentator results into the new layout (so nothing is re-run).

  python scripts/import_legacy_totalseg.py --legacy-dir /home/jovyan/data/<folder with old csv and predictions> \
      --model totalseg_lesions --dataset waw_tace [--symlink] [--gpu-name "Tesla T4"]

Reads  totalsegmentator_cohort_metrics[_vessels].csv  and the folder  totalsegmentator_predictions[_vessels]/
Writes models/<model>/results/<dataset>/ct_only/inference/{predictions/, inference_log.csv}
The old `seconds` column covered inference plus scoring, so it is stored in seconds_total; seconds_inference stays
empty for these rows and they are labelled source=legacy_colab in the compute tables.
"""
import _bootstrap  # noqa: F401
import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

import config
from common.io_utils import read_csv, save_csv_atomic
from common.modes import autonomy
from common.paths import RunPaths

OLD = {
    "totalseg_lesions": dict(metrics="totalsegmentator_cohort_metrics.csv", pred="totalsegmentator_predictions",
                             tag="lesions", success="lesions_segmentation_success"),
    "totalseg_vessels": dict(metrics="totalsegmentator_cohort_metrics_vessels.csv", pred="totalsegmentator_predictions_vessels",
                             tag="vessels", success="vessels_segmentation_success"),
}


def find_one(root, name, is_dir):
    for p in Path(root).rglob(name):
        if p.is_dir() == is_dir:
            return p
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legacy-dir", required=True)
    ap.add_argument("--model", required=True, choices=list(OLD))
    ap.add_argument("--dataset", default="waw_tace", choices=list(config.DATASETS))
    ap.add_argument("--symlink", action="store_true", help="link the files instead of copying them")
    ap.add_argument("--gpu-name", default="unknown (Colab)")
    a = ap.parse_args(argv)

    o = OLD[a.model]
    metrics_csv, pred_dir = find_one(a.legacy_dir, o["metrics"], False), find_one(a.legacy_dir, o["pred"], True)
    if metrics_csv is None or pred_dir is None:
        sys.exit(f"could not find {o['metrics']} and {o['pred']}/ under {a.legacy_dir}")
    paths = RunPaths(a.model, a.dataset, "ct_only")
    paths.predictions_dir.mkdir(parents=True, exist_ok=True)
    old = read_csv(metrics_csv)
    rows, n_copied = [], 0
    for r in old.to_dict("records"):
        ok = str(r.get(o["success"], "")).strip().lower() in ("true", "1")
        src = pred_dir / f"{r['patient_id']}_{int(r['phase'])}_pred_{o['tag']}_binary.nii.gz"
        dst = paths.predictions_dir / f"{r['patient_id']}_{int(r['phase'])}.nii.gz"
        status = "ok" if ok and src.exists() else "failed"
        if status == "ok" and not dst.exists():
            if a.symlink:
                dst.symlink_to(src.resolve())
            else:
                shutil.copy2(src, dst)
            n_copied += 1
        rows.append(dict(dataset=a.dataset, model=a.model, input_mode="ct_only", autonomy=autonomy("ct_only"),
                         patient_id=str(r["patient_id"]), phase=int(r["phase"]), status=status,
                         error="" if status == "ok" else str(r.get("error", "missing prediction file")),
                         seconds_inference=float("nan"), seconds_total=r.get("seconds", float("nan")),
                         device="gpu", gpu_name=a.gpu_name, gpu_peak_mem_mb=float("nan"),
                         gpu_baseline_mem_mb=float("nan"), gpu_util_mean_pct=float("nan"), hostname="colab",
                         timestamp_utc="", source="legacy_colab",
                         prediction_path=str(dst.relative_to(paths.run_dir)) if status == "ok" else ""))
    save_csv_atomic(rows, paths.inference_log)
    print(f"{len(rows)} rows | predictions imported {n_copied} | log {paths.inference_log}")
    print("next: python scripts/run_inference.py --model", a.model, "--dataset", a.dataset, "--mode ct_only   (finishes the rest)")


if __name__ == "__main__":
    main()
