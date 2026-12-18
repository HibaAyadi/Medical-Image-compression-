#!/usr/bin/env python
"""Margin study from the STORED evaluation tables only (no images, no model, no re-inference).

A margin of m mm = the predicted tumor dilated by m mm. analysis_lesions.csv stores, per ground-truth lesion,
the distance of every lesion voxel to the prediction (max = margin needed to cover the whole lesion) and the
covered fraction at a grid of margins; analysis_pairs.csv stores the dilated prediction volume at the same grid.

  python scripts/margin_study.py --dataset waw_tace --model totalseg_lesions --mode ct_only
  python scripts/margin_study.py --dataset mct_ldiag --group-by size_bin tumor_class phase_name location_category

Output in validation/margin/:
  margin_curve_overall.csv      % lesions fully covered, mean covered fraction, ROI volume cost, per margin
  margin_required_by_<col>.csv  required margin quantiles and margin for each coverage target, per group
  margin_required_per_pair.csv  margin that covers every lesion of a pair
  margin_curves.png             coverage and cost curves
All runs: comparisons/<dataset>/margin_comparison.csv
"""
import _bootstrap  # noqa: F401
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from common.io_utils import save_csv_atomic
from common.paths import existing_runs
from evaluation import aggregate, geometry
from evaluation.margin import COV_COLS, ROI_COLS

DEFAULT_GROUPS = ("size_bin", "location_category", "phase_name", "tumor_class")


def margin_for_target(les, target):
    """Smallest margin (mm) after which `target` of all lesions are fully covered; NaN if not reachable within
    MARGIN_MAX_MM (missed far from any prediction). Lesions the prediction never gets close to count as uncovered."""
    if les.empty:
        return np.nan
    v = np.sort(np.where(les.margin_capped, np.inf, les.dist_max_mm.to_numpy()))
    val = v[int(np.ceil(target * len(v))) - 1]
    return float(val) if np.isfinite(val) else np.nan


def curve_overall(les, pairs):
    rows = []
    for m, cov_col, roi_col in zip(config.MARGIN_GRID_MM, COV_COLS, ROI_COLS):
        full = (~les.margin_capped) & (les.dist_max_mm <= m + 1e-6)
        r = dict(margin_mm=m, pct_lesions_fully_covered=100 * full.mean(),
                 mean_lesion_covered_fraction=les[cov_col].mean())
        valid = pairs[pairs.pred_ml > 0]
        r.update(roi_ml_median=valid[roi_col].median(),
                 roi_over_pred_median=(valid[roi_col] / valid.pred_ml).median(),
                 roi_over_liver_median=(valid[roi_col] / valid.liver_ml).median() if valid.liver_ml.notna().any() else np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


def required_by_group(les, col):
    rows = []
    for val, g in les.groupby(col, observed=True):
        reach = g[~g.margin_capped].dist_max_mm
        r = dict(**{col: val}, n_lesions=len(g), n_not_reachable=int(g.margin_capped.sum()),
                 required_p50_mm=reach.quantile(0.5) if len(reach) else np.nan,
                 required_p90_mm=reach.quantile(0.9) if len(reach) else np.nan,
                 required_max_mm=reach.max() if len(reach) else np.nan)
        for t in config.MARGIN_TARGETS:
            r[f"margin_for_{int(round(t * 100))}pct_mm"] = margin_for_target(g, t)
        rows.append(r)
    return pd.DataFrame(rows)


def per_pair(les):
    g = les.groupby(["patient_id", "phase"])
    out = g.agg(n_lesions=("lesion_id", "size"), n_not_reachable=("margin_capped", "sum"),
                required_margin_all_lesions_mm=("dist_max_mm", "max")).reset_index()
    return out


def plot(rp, les, curve, groups_used):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    grid = np.arange(0, config.MARGIN_MAX_MM + 0.5, 0.5)
    def cover(l):
        return [100 * ((~l.margin_capped) & (l.dist_max_mm <= m)).mean() for m in grid]
    ax[0].plot(grid, cover(les), "k", lw=2, label=f"all lesions (n={len(les)})")
    if "size_bin" in les:
        for val, g in les.groupby("size_bin", observed=True):
            ax[0].plot(grid, cover(g), lw=1, label=f"{val} (n={len(g)})")
    ax[0].set(xlabel="margin around the prediction (mm)", ylabel="lesions fully covered (%)",
              title=f"{rp.model} | {rp.mode}", xlim=(0, min(config.MARGIN_MAX_MM, 40)), ylim=(0, 100))
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    ax[1].plot(curve.margin_mm, curve.roi_over_pred_median, "o-", label="dilated volume / predicted volume (median)")
    if curve.roi_over_liver_median.notna().any():
        ax2 = ax[1].twinx()
        ax2.plot(curve.margin_mm, 100 * curve.roi_over_liver_median, "s--", color="tab:red", label="dilated volume / liver (%)")
        ax2.set_ylabel("percent of liver volume", color="tab:red")
    ax[1].set(xlabel="margin (mm)", ylabel="volume ratio", title="cost of the margin")
    ax[1].legend(fontsize=8, loc="upper left")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(rp.margin_dir / "margin_curves.png", dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(config.DATASETS))
    ap.add_argument("--model", nargs="+", default=None)
    ap.add_argument("--mode", nargs="+", default=None)
    ap.add_argument("--group-by", nargs="+", default=list(DEFAULT_GROUPS))
    a = ap.parse_args(argv)

    comparison = []
    for rp in existing_runs(a.dataset, a.model, a.mode):
        pairs, les, _ = aggregate.load_validation(rp)
        if les.empty or "dist_max_mm" not in les:
            print(f"skip {rp.model}/{rp.mode}: no lesion table with distances (run scripts/run_evaluation.py --force)")
            continue
        les["size_bin"] = pd.Categorical(les["size_bin"], categories=geometry.size_bin_order(), ordered=True)
        rp.margin_dir.mkdir(parents=True, exist_ok=True)
        curve = curve_overall(les, pairs)
        curve.to_csv(rp.margin_dir / "margin_curve_overall.csv", index=False)
        per_pair(les).to_csv(rp.margin_dir / "margin_required_per_pair.csv", index=False)
        print(f"\n=== {rp.model} | {rp.mode} | lesions {len(les)} | not reachable within {config.MARGIN_MAX_MM} mm: "
              f"{int(les.margin_capped.sum())} ===")
        print(curve.round(3).to_string(index=False))
        rec = dict(dataset=rp.dataset, model=rp.model, input_mode=rp.mode, n_lesions=len(les),
                   n_not_reachable=int(les.margin_capped.sum()))
        for t in config.MARGIN_TARGETS:
            rec[f"margin_for_{int(round(t * 100))}pct_mm"] = margin_for_target(les, t)
        comparison.append(rec)
        for col in a.group_by:
            if col not in les:
                continue
            tab = required_by_group(les, col)
            tab.to_csv(rp.margin_dir / f"margin_required_by_{col}.csv", index=False)
            print(f"\n--- required margin by {col} ---")
            print(tab.round(2).to_string(index=False))
        plot(rp, les, curve, a.group_by)
        print(f"\nsaved in {rp.margin_dir}")
    if comparison:
        out = config.COMPARISON_DIR / a.dataset / "margin_comparison.csv"
        save_csv_atomic(comparison, out)
        print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
