#!/usr/bin/env python
"""Contact sheets of representative random cases, per category, from the stored predictions.

  python scripts/visualize_samples.py --dataset waw_tace --model totalseg_lesions --mode ct_only
  python scripts/visualize_samples.py --dataset mct_ldiag --model totalseg_lesions --categories quality size --n 6

Categories (one PNG each, one row per value, --n random samples per row):
  quality         good / medium / bad lesions (lesion_recall, thresholds in config.VIS_*)
  size            small / medium / large lesions (config.VIS_SMALL_MM, VIS_LARGE_MM)
  location        inside / partial / outside the liver
  phase           one row per contrast phase
  tumor_class     one row per tumor class
  false_positive  predicted components that overlap no ground truth
Green contour = ground truth, red contour = prediction. The studied lesion is highlighted by the title.
Output: validation/figures/<category>.png and selected_samples_<category>.csv
"""
import _bootstrap  # noqa: F401
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

import config
from common.cases import load_cases
from common.lesions import label_lesions
from common.paths import existing_runs
from evaluation import aggregate

CATEGORIES = ("quality", "size", "location", "phase", "tumor_class", "false_positive")


def groups_for(category, les, comps):
    """dict: row label -> DataFrame of candidate lesions (or FP components)."""
    if category == "false_positive":
        fp = comps[comps.kind == "FP"] if len(comps) else comps
        return {"false positive": fp}
    if les.empty:
        return {}
    if category == "quality":
        r = les.lesion_recall
        return {"good": les[r >= config.VIS_GOOD_RECALL],
                "medium": les[(r >= config.VIS_BAD_RECALL) & (r < config.VIS_GOOD_RECALL)],
                "bad (incl. missed)": les[r < config.VIS_BAD_RECALL]}
    if category == "size":
        d = les.equiv_diameter_mm
        return {f"small (<{config.VIS_SMALL_MM} mm)": les[d < config.VIS_SMALL_MM],
                "medium": les[(d >= config.VIS_SMALL_MM) & (d < config.VIS_LARGE_MM)],
                f"large (>={config.VIS_LARGE_MM} mm)": les[d >= config.VIS_LARGE_MM]}
    col = {"location": "location_category", "phase": "phase_name", "tumor_class": "tumor_class"}[category]
    return {str(v): g for v, g in les.groupby(col)}


def axial_axis(affine):
    codes = nib.aff2axcodes(affine)
    for i, c in enumerate(codes):
        if c in ("S", "I"):
            return i
    return 2


def render(case, pred_path, kind, item_id):
    """Axial slice through the largest area of the studied lesion/component, cropped around it."""
    ct_img = case.load_ct_image()
    shape = tuple(ct_img.shape[:3])
    ct = np.asarray(ct_img.dataobj)
    gt = case.load_gt_tumor(shape)
    pred = np.asarray(nib.load(str(pred_path)).dataobj) > 0
    lab, order = label_lesions(pred if kind == "comp" else gt)
    target = lab == order[item_id - 1]
    ax_i = axial_axis(ct_img.affine)
    other = [i for i in range(3) if i != ax_i]
    area = target.sum(axis=tuple(other))
    z = int(np.argmax(area))
    sl = lambda a: np.take(a, z, axis=ax_i)
    spacing = np.array(ct_img.header.get_zooms()[:3])
    t2 = sl(target)
    idx = np.argwhere(t2)
    lo, hi = idx.min(0), idx.max(0)
    half = [max(int(np.ceil(config.VIS_CONTEXT_MM / spacing[o])), int(1.2 * (hi[j] - lo[j]) / 2 + 4)) for j, o in enumerate(other)]
    cen = ((lo + hi) // 2)
    win = tuple(slice(max(0, cen[j] - half[j]), min(t2.shape[j], cen[j] + half[j])) for j in range(2))
    return sl(ct)[win], sl(gt)[win], sl(pred)[win], t2[win]


def draw(ax, ct, gt, pred, target, title):
    lvl, wid = config.VIS_WINDOW
    ax.imshow(np.rot90(np.clip(ct, lvl - wid / 2, lvl + wid / 2)), cmap="gray", vmin=lvl - wid / 2, vmax=lvl + wid / 2)
    for m, color in ((gt, "lime"), (pred, "red")):
        if m.any():
            ax.contour(np.rot90(m.astype(float)), levels=[0.5], colors=color, linewidths=0.9)
    ax.set_title(title, fontsize=7)
    ax.axis("off")


def contact_sheet(rp, category, les, comps, cases, n, seed):
    groups = groups_for(category, les, comps)
    if not groups:
        print(f"  {category}: nothing to show")
        return
    kind = "comp" if category == "false_positive" else "lesion"
    idcol = "comp_id" if kind == "comp" else "lesion_id"
    picks = {k: g.sample(min(n, len(g)), random_state=seed) for k, g in groups.items() if len(g)}
    rows_labels = list(groups)
    fig, axes = plt.subplots(len(rows_labels), n, figsize=(2.6 * n, 2.9 * len(rows_labels)), squeeze=False)
    chosen = []
    for r, label in enumerate(rows_labels):
        for c in range(n):
            ax = axes[r][c]
            ax.axis("off")
            if label not in picks or c >= len(picks[label]):
                continue
            row = picks[label].iloc[c]
            case = cases[(str(row.patient_id), int(row.phase))]
            try:
                ct, gt, pred, tgt = render(case, rp.prediction(case), kind, int(row[idcol]))
                info = (f"{case.stem} #{int(row[idcol])} {row.equiv_diameter_mm:.0f}mm"
                        + (f" rec {row.lesion_recall:.2f}" if kind == "lesion" else f" in-gt {row.frac_in_gt:.2f}")
                        + f"\n{case.phase_name} {case.tumor_class} | {row.location_category}")
                draw(ax, ct, gt, pred, tgt, info)
            except Exception as e:
                ax.set_title(f"{case.stem}: {type(e).__name__}", fontsize=6)
            chosen.append(dict(category=category, row=label, patient_id=row.patient_id, phase=int(row.phase),
                               item_id=int(row[idcol]), kind=kind))
        axes[r][0].text(-0.05, 0.5, label, transform=axes[r][0].transAxes, rotation=90, va="center", ha="right", fontsize=9)
    fig.suptitle(f"{rp.model} | {rp.dataset} | {rp.mode} | {category}  (green = ground truth, red = prediction)", fontsize=9)
    fig.tight_layout()
    rp.figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(rp.figures_dir / f"{category}.png", dpi=140)
    plt.close(fig)
    pd.DataFrame(chosen).to_csv(rp.figures_dir / f"selected_samples_{category}.csv", index=False)
    print(f"  {category}: saved {rp.figures_dir / (category + '.png')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(config.DATASETS))
    ap.add_argument("--model", nargs="+", default=None)
    ap.add_argument("--mode", nargs="+", default=None)
    ap.add_argument("--categories", nargs="+", default=list(CATEGORIES), choices=CATEGORIES)
    ap.add_argument("--n", type=int, default=config.VIS_N)
    ap.add_argument("--seed", type=int, default=config.VIS_SEED)
    a = ap.parse_args(argv)
    cases = {c.key: c for c in load_cases(a.dataset)}
    for rp in existing_runs(a.dataset, a.model, a.mode):
        pairs, les, comps = aggregate.load_validation(rp)
        if les.empty:
            print(f"skip {rp.model}/{rp.mode}: no lesion table (run scripts/run_evaluation.py)")
            continue
        print(f"\n{rp.model} | {rp.mode}")
        for cat in a.categories:
            contact_sheet(rp, cat, les, comps, cases, a.n, a.seed)


if __name__ == "__main__":
    main()
