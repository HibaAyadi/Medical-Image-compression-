#!/usr/bin/env python
"""Summary tables from the stored evaluation (no images, no model needed).

  python scripts/report.py --dataset waw_tace --model totalseg_lesions totalseg_vessels --mode ct_only
  python scripts/report.py --dataset mct_ldiag            # every run found for this dataset

Per run: validation/reports/*.csv  (overall, by_phase, by_tumor_class, by_tumor_class_phase, by_size,
         by_location, by_size_location, by_phase_size, by_class_size, lesion_status, compute)
All runs: comparisons/<dataset>/model_comparison.csv
"""
import _bootstrap  # noqa: F401
import argparse

import pandas as pd

import config
from common.io_utils import save_csv_atomic
from common.paths import existing_runs
from evaluation import aggregate


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(config.DATASETS))
    ap.add_argument("--model", nargs="+", default=None)
    ap.add_argument("--mode", nargs="+", default=None)
    ap.add_argument("--quiet", action="store_true", help="only write the files")
    a = ap.parse_args(argv)

    rows = []
    for rp in existing_runs(a.dataset, a.model, a.mode):
        pairs, les, comps = aggregate.load_validation(rp)
        if pairs.empty:
            print(f"skip {rp.model}/{rp.mode}: no validation tables (run scripts/run_evaluation.py)")
            continue
        log = aggregate.read_log(rp)
        tables = aggregate.run_tables(pairs, les, comps, log)
        rp.reports_dir.mkdir(parents=True, exist_ok=True)
        for name, t in tables.items():
            t.to_csv(rp.reports_dir / f"{name}.csv")
            if not a.quiet and name in ("overall", "by_phase", "by_tumor_class", "by_size", "by_location", "compute"):
                print(f"\n=== {rp.model} | {rp.mode} | {name} ===")
                print(t.to_string())
        rows.append(aggregate.comparison_row(rp, pairs, les, comps, log))
    if rows:
        out = config.COMPARISON_DIR / a.dataset / "model_comparison.csv"
        save_csv_atomic(rows, out, ("dataset", "model", "input_mode", "autonomy"))
        print(f"\n=== comparison ===\n{pd.DataFrame(rows).set_index(['model', 'input_mode']).T.to_string(float_format=lambda v: f'{v:.4f}')}")
        print(f"\nsaved: {out}")
    else:
        print("no runs with validation tables found")


if __name__ == "__main__":
    main()
