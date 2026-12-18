"""All summary tables (phase, tumor class, size, location, compute). Reports and comparisons use only this module."""
import numpy as np
import pandas as pd

import config
from common.io_utils import read_csv
from evaluation import geometry

COMPUTE_COLS = ["seconds_inference", "seconds_total", "device", "gpu_name", "gpu_peak_mem_mb", "gpu_util_mean_pct"]


def read_log(paths):
    return read_csv(paths.inference_log) if paths.inference_log.exists() else pd.DataFrame()


def attach_compute(pairs, log):
    """Adds per-instance time and GPU columns from the inference log to the pair table (idempotent)."""
    pairs = pairs.drop(columns=[c for c in COMPUTE_COLS if c in pairs.columns])
    if log is None or log.empty:
        return pairs
    keep = log[log.status == "ok"][["patient_id", "phase", *[c for c in COMPUTE_COLS if c in log.columns]]]
    return pairs.merge(keep, on=["patient_id", "phase"], how="left")


def _read_optional(path):
    return read_csv(path) if path.exists() else pd.DataFrame()


def load_validation(paths):
    pairs = _read_optional(paths.pairs_csv)
    les = _read_optional(paths.lesions_csv)
    comps = _read_optional(paths.components_csv)
    if len(pairs) and "error" in pairs:
        pairs = pairs[pairs.error.fillna("") == ""].copy()
    if len(pairs):
        pairs = attach_compute(pairs, read_log(paths))
    return pairs, les, comps


def _pct(s):
    return round(100 * s.mean(), 1)


def lesion_summary(les, by):
    """Lesion-level table grouped by any lesion column (size_bin, location_category, phase_name, tumor_class, ...)."""
    if les.empty:
        return pd.DataFrame()
    g = les.groupby(by, observed=True)
    spec = dict(n_lesions=("lesion_id", "size"),
                detected_any_pct=("detected_any", _pct), detected_good_pct=("detected_good", _pct),
                n_missed=("status", lambda s: int((s == "missed").sum())),
                mean_lesion_recall=("lesion_recall", lambda s: round(s.mean(), 3)),
                median_volume_ml=("volume_ml", lambda s: round(s.median(), 2)))
    if "delta_hu" in les:
        spec["median_delta_hu"] = ("delta_hu", lambda s: round(s.median(), 1))
    out = g.agg(**spec)
    if "dist_max_mm" in les:
        reach = les[~les.margin_capped].groupby(by, observed=True)["dist_max_mm"]
        out["required_margin_median_mm"] = reach.median().round(2)
        out["not_reachable_within_max"] = g["margin_capped"].sum().astype(int)
    return out


def group_summary(pairs, les, comps, by):
    """Pair-level + lesion-level + false-positive table for columns that exist in all three tables
    (phase_name, tumor_class)."""
    by = [by] if isinstance(by, str) else list(by)
    p = pairs.groupby(by, observed=True).agg(
        n_pairs=("patient_id", "size"), dice_mean=("dice", lambda s: round(s.mean(), 4)),
        dice_median=("dice", lambda s: round(s.median(), 4)),
        recall_mean=("recall", lambda s: round(s.mean(), 4)), precision_mean=("precision", lambda s: round(s.mean(), 4)))
    out = p.join(lesion_summary(les, by), how="outer")
    if not comps.empty:
        fp = comps[comps.kind == "FP"].groupby(by, observed=True).size().rename("fp_components")
        out = out.join(fp, how="left")
        out["fp_components"] = out["fp_components"].fillna(0).astype(int)
        out["fp_components_per_pair"] = (out["fp_components"] / out["n_pairs"]).round(2)
    return out


def overall_row(pairs, les, comps, label="all"):
    tmp_p, tmp_l, tmp_c = pairs.assign(_g=label), les.assign(_g=label), comps.assign(_g=label)
    return group_summary(tmp_p, tmp_l, tmp_c, "_g")


def compute_summary(log):
    """Time and GPU per instance, grouped by hardware. The overall row is the average over the whole dataset."""
    if log is None or log.empty:
        return pd.DataFrame()
    ok = log[log.status == "ok"].copy()
    if ok.empty:
        return pd.DataFrame()
    ok["hardware"] = ok.get("gpu_name", "unknown").astype(str) + " | " + ok.get("device", "").astype(str)
    agg = dict(n_instances=("patient_id", "size"),
               mean_s_inference=("seconds_inference", "mean"), median_s_inference=("seconds_inference", "median"),
               min_s_inference=("seconds_inference", "min"), max_s_inference=("seconds_inference", "max"),
               total_s_inference=("seconds_inference", "sum"), mean_s_total=("seconds_total", "mean"),
               mean_gpu_peak_mem_mb=("gpu_peak_mem_mb", "mean"), max_gpu_peak_mem_mb=("gpu_peak_mem_mb", "max"),
               mean_gpu_util_pct=("gpu_util_mean_pct", "mean"))
    by_hw = ok.groupby("hardware").agg(**agg)
    overall = ok.assign(hardware="ALL (whole dataset)").groupby("hardware").agg(**agg)
    return pd.concat([overall, by_hw]).round(2)


def run_tables(pairs, les, comps, log):
    """Every table the user needs for one run, as a dict name -> DataFrame."""
    t = {}
    if pairs.empty:
        return t
    t["overall"] = overall_row(pairs, les, comps)
    t["by_phase"] = group_summary(pairs, les, comps, "phase_name")
    t["by_tumor_class"] = group_summary(pairs, les, comps, "tumor_class")
    t["by_tumor_class_phase"] = group_summary(pairs, les, comps, ["tumor_class", "phase_name"])
    if not les.empty:
        les = les.copy()
        les["size_bin"] = pd.Categorical(les["size_bin"], categories=geometry.size_bin_order(), ordered=True)
        t["by_size"] = lesion_summary(les, "size_bin")
        t["by_location"] = lesion_summary(les, "location_category")
        t["by_size_location"] = lesion_summary(les, ["size_bin", "location_category"])
        t["by_phase_size"] = lesion_summary(les, ["phase_name", "size_bin"])
        t["by_class_size"] = lesion_summary(les, ["tumor_class", "size_bin"])
        t["lesion_status"] = les.status.value_counts().rename("n").to_frame().assign(
            percent=lambda x: (100 * x.n / x.n.sum()).round(1))
    t["compute"] = compute_summary(log)
    return t


def comparison_row(paths, pairs, les, comps, log):
    """One line per run (model + input mode) for the comparison table."""
    first = log.iloc[0] if len(log) else {}
    row = dict(dataset=paths.dataset, model=paths.model, input_mode=paths.mode,
               autonomy=first.get("autonomy", ""), n_pairs=len(pairs),
               dice_mean=pairs.dice.mean(), dice_median=pairs.dice.median(),
               recall_mean=pairs.recall.mean(), precision_mean=pairs.precision.mean())
    if len(les):
        row.update(gt_lesions=len(les), lesions_detected_any_pct=100 * les.detected_any.mean(),
                   lesions_detected_good_pct=100 * les.detected_good.mean(), lesions_missed=int((les.status == "missed").sum()))
    if len(comps):
        row.update(fp_components=int((comps.kind == "FP").sum()), tp_components=int((comps.kind == "TP").sum()))
    ok = log[log.status == "ok"] if len(log) else log
    if len(ok):
        row.update(mean_s_inference=ok.seconds_inference.mean(), total_s_inference=ok.seconds_inference.sum(),
                   gpu_names=" / ".join(sorted(set(ok.gpu_name.astype(str)))),
                   max_gpu_peak_mem_mb=ok.gpu_peak_mem_mb.max())
    return row
