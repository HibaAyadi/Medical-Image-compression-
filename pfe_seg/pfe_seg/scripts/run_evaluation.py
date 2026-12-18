#!/usr/bin/env python
"""Evaluate the stored predictions of one run. Same code for every model, dataset and input mode.

  python scripts/run_evaluation.py --model totalseg_lesions --dataset waw_tace --mode ct_only [--limit 5]

Output (models/<model>/results/<dataset>/<mode>/validation/):
  analysis_pairs.csv       one row per patient-phase pair
  analysis_lesions.csv     one row per ground-truth lesion (size, location, contrast, coverage, distance to prediction)
  analysis_components.csv  one row per predicted component (TP or FP)
"""
import _bootstrap  # noqa: F401
import argparse
import gc
import time

import pandas as pd

import config
from common.cases import load_cases
from common.io_utils import read_csv, save_csv_atomic
from common.modes import MODES, autonomy
from common.paths import RunPaths
from evaluation import aggregate
from evaluation.analyze_pair import analyze_pair

CONTEXT = ("dataset", "model", "input_mode", "autonomy", "patient_id", "phase", "phase_name", "tumor_class")


def _grouped(path):
    out = {}
    if path.exists():
        try:
            for (p, ph), g in read_csv(path).groupby(["patient_id", "phase"]):
                out[(str(p), int(ph))] = g.to_dict("records")
        except pd.errors.EmptyDataError:
            pass
    return out


def run_evaluation(model, dataset, mode, limit=None, force=False):
    paths = RunPaths(model, dataset, mode)
    paths.validation_dir.mkdir(parents=True, exist_ok=True)
    ctx = dict(dataset=dataset, model=model, input_mode=mode, autonomy=autonomy(mode))
    cases = [c for c in load_cases(dataset) if paths.prediction(c).exists()]
    if limit:
        cases = cases[:limit]
    print(f"\n{'=' * 70}\nVALIDATION {model} | {dataset} | {mode} | {len(cases)} cases with a stored prediction")

    pair_rows = {}
    if paths.pairs_csv.exists() and not force:
        for r in read_csv(paths.pairs_csv).to_dict("records"):
            pair_rows[(str(r["patient_id"]), int(r["phase"]))] = r
    les_rows = _grouped(paths.lesions_csv) if not force else {}
    comp_rows = _grouped(paths.components_csv) if not force else {}

    def done(key):
        r = pair_rows.get(key)
        return r is not None and str(r.get("error", "")) in ("", "nan")

    todo = [c for c in cases if not done(c.key)]
    print(f"already analyzed: {len(cases) - len(todo)} | to analyze now: {len(todo)}")

    def save_all():
        pairs = aggregate.attach_compute(pd.DataFrame(list(pair_rows.values())), aggregate.read_log(paths))
        save_csv_atomic(pairs.to_dict("records"), paths.pairs_csv, CONTEXT)
        for rows, path in ((les_rows, paths.lesions_csv), (comp_rows, paths.components_csv)):
            flat = [r for v in rows.values() for r in v]
            if flat:
                save_csv_atomic(flat, path, CONTEXT)

    t_start = time.time()
    for i, c in enumerate(todo, 1):
        t0 = time.time()
        try:
            rec, lr, cr = analyze_pair(c, paths.prediction(c))
            for row in (rec, *lr, *cr):
                row.update(ctx)
            les_rows[c.key], comp_rows[c.key] = lr, cr
            print(f"[{i}/{len(todo)}] {c.stem} | lesions {rec['n_gt_lesions']} (missed {rec['n_lesions_missed']}, "
                  f"poor {rec['n_lesions_poor']}, good {rec['n_lesions_good']}) | FP comps {rec['n_fp_components']} "
                  f"| Dice {rec['dice']:.3f} | {time.time() - t0:.0f}s", flush=True)
        except Exception as e:
            rec = dict(patient_id=c.patient_id, phase=c.phase, phase_name=c.phase_name, tumor_class=c.tumor_class,
                       error=f"{type(e).__name__}: {e}", **ctx)
            les_rows[c.key], comp_rows[c.key] = [], []
            print(f"[{i}/{len(todo)}] {c.stem} FAILED: {rec['error']}", flush=True)
        pair_rows[c.key] = rec
        if i % config.SAVE_EVERY == 0:
            save_all()
            avg = (time.time() - t_start) / i
            print(f"   saved | avg {avg:.0f}s/pair | ETA {avg * (len(todo) - i) / 60:.0f} min", flush=True)
        gc.collect()
    save_all()
    n_fail = sum(1 for r in pair_rows.values() if str(r.get("error", "")) not in ("", "nan"))
    print(f"\ndone: {len(pair_rows) - n_fail} ok, {n_fail} failed -> {paths.validation_dir}")
    print("next: python scripts/report.py --dataset", dataset, "--model", model, "--mode", mode)
    return paths


def main(argv=None):
    from common.registry import list_models
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list_models())
    ap.add_argument("--dataset", required=True, choices=list(config.DATASETS))
    ap.add_argument("--mode", default="ct_only", choices=list(MODES))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="recompute everything (needed after changing config thresholds)")
    a = ap.parse_args(argv)
    run_evaluation(a.model, a.dataset, a.mode, a.limit, a.force)


if __name__ == "__main__":
    main()
