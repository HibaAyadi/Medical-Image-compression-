"""One generic inference loop for every model and every input mode.

Per case: build the mode inputs, call model.predict, save the binary mask as predictions/<patient>_<phase>.nii.gz,
and append one row to inference_log.csv (timing, GPU, status). Safe to stop and restart.
"""
import json
import subprocess
import time

import nibabel as nib
import numpy as np
import pandas as pd

import config
from common.cases import load_cases
from common.compute import GpuMonitor, detect_device, hardware_info
from common.io_utils import append_json_list, read_csv, remove_path, save_csv_atomic
from common.modes import MODES, MissingInput, autonomy, build_inputs
from common.paths import RunPaths
from common.progress import Heartbeat, fmt_time

LOG_FIRST_COLUMNS = ("dataset", "model", "input_mode", "autonomy", "patient_id", "phase", "status")


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.REPO_DIR,
                              capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def run_inference(model, dataset, mode, device="auto", limit=None, force=False, keep_raw=True, only=None):
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; valid: {list(MODES)}")
    if mode not in model.supported_modes:
        raise ValueError(f"model {model.key} supports {model.supported_modes}, not {mode!r}")
    paths = RunPaths(model.key, dataset, mode)
    device = detect_device(device)
    hw = hardware_info(device)
    cases = load_cases(dataset, only=only)

    log = {}
    if paths.inference_log.exists():
        for r in read_csv(paths.inference_log).to_dict("records"):
            log[(str(r["patient_id"]), int(r["phase"]))] = r

    def finished(c):
        r = log.get(c.key)
        if r is None:
            return False
        if r["status"] == "excluded":
            return True
        return r["status"] == "ok" and paths.prediction(c).exists() and not force

    pending = [c for c in cases if not finished(c)]
    if limit:
        pending = pending[:limit]
    print(f"\n{'=' * 70}\n{model.key} | {dataset} | mode {mode} ({autonomy(mode)}) | device {device} | GPU {hw['gpu_name']}")
    print(f"  cases {len(cases)} | to run now {len(pending)} | output {paths.run_dir}")
    if device == "cpu":
        print("  WARNING: no GPU found, this will be slow")

    t_load = time.time()
    model.load(device)
    load_s = time.time() - t_load

    t_start, n_done = time.time(), 0
    for i, c in enumerate(pending, 1):
        row = dict(dataset=dataset, model=model.key, input_mode=mode, autonomy=autonomy(mode),
                   patient_id=c.patient_id, phase=c.phase, phase_name=c.phase_name, tumor_class=c.tumor_class,
                   status="failed", error="", seconds_inference=float("nan"), seconds_total=float("nan"),
                   device=device, gpu_name=hw["gpu_name"], gpu_peak_mem_mb=float("nan"),
                   gpu_baseline_mem_mb=float("nan"), gpu_util_mean_pct=float("nan"), hostname=hw["hostname"],
                   timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), source="run",
                   prediction_path="")
        avg = (time.time() - t_start) / n_done if n_done else None
        eta = f"ETA ~{fmt_time(avg * (len(pending) - i + 1))}" if avg else "ETA ?"
        print(f"\n[{i}/{len(pending)}] {model.key} | patient {c.patient_id}, phase {c.phase} | {eta}", flush=True)
        t0 = time.time()
        out = paths.prediction(c)
        try:
            if (dataset, c.patient_id, c.phase) in model.excluded_cases:
                row["status"] = "excluded"
                row["error"] = "listed in model.excluded_cases (known hang)"
                raise MissingInput(row["error"])
            ct_img = c.load_ct_image()
            inputs = build_inputs(c, mode, ct_img)
            with Heartbeat(f"{model.key} {c.stem}", config.HEARTBEAT_S, ctx=f"case {i}/{len(pending)} | {eta}") as hb:
                hb.set("inference")
                with GpuMonitor() as gm:
                    t1 = time.time()
                    mask = np.asarray(model.predict(c, inputs, paths.raw_dir, device, paths.logs_dir / f"{c.stem}.log")) > 0
                    row["seconds_inference"] = round(time.time() - t1, 2)
                hb.set("saving")
            if mask.shape != tuple(ct_img.shape[:3]):
                raise ValueError(f"prediction shape {mask.shape} != CT shape {tuple(ct_img.shape[:3])}")
            out.parent.mkdir(parents=True, exist_ok=True)
            img = nib.Nifti1Image(mask.astype(np.uint8), ct_img.affine)
            img.set_data_dtype(np.uint8)
            nib.save(img, str(out))
            row.update(status="ok", prediction_path=str(out.relative_to(paths.run_dir)),
                       gpu_peak_mem_mb=gm.peak_mb, gpu_baseline_mem_mb=gm.baseline_mb, gpu_util_mean_pct=gm.util_mean_pct)
            print(f"  -> ok | {row['seconds_inference']} s | predicted voxels {int(mask.sum())}", flush=True)
            if not keep_raw:
                for f in paths.raw_dir.glob(f"{c.stem}*"):
                    remove_path(f)
        except MissingInput as e:
            row["status"] = row["status"] if row["status"] == "excluded" else "skipped_missing_input"
            row["error"] = str(e)
            print(f"  -> {row['status']}: {e}", flush=True)
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
            print(f"  -> FAILED: {row['error']}", flush=True)
            remove_path(out)
        row["seconds_total"] = round(time.time() - t0, 2)
        log[c.key] = row
        save_csv_atomic(log.values(), paths.inference_log, LOG_FIRST_COLUMNS)
        n_done += 1

    df = pd.DataFrame(list(log.values()))
    ok = df[df.status == "ok"] if len(df) else df
    n_ok_now = sum(1 for c in pending if log[c.key]["status"] == "ok")
    summary = dict(timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), model=model.key,
                   dataset=dataset, input_mode=mode, autonomy=autonomy(mode), hardware=hw,
                   git_commit=_git_commit(), model_software=model.software_info(),
                   bbox_padding_mm=config.BBOX_PADDING_MM if mode == "gt_tumor_bbox" else None,
                   model_load_seconds=round(load_s, 2), cases_in_dataset=len(cases), run_now=len(pending),
                   ok_now=n_ok_now, total_ok=int(len(ok)),
                   mean_seconds_inference_now=float(np.nanmean([log[c.key]["seconds_inference"] for c in pending]))
                   if pending else None, wall_seconds=round(time.time() - t_start, 1))
    append_json_list(paths.run_info, summary)
    print(f"\n{model.key} | {dataset} | {mode}: {len(ok)}/{len(cases)} cases ok | run now {len(pending)} "
          f"| wall {fmt_time(time.time() - t_start)}")
    if len(ok):
        print(f"  mean inference time per case over all ok cases: {ok.seconds_inference.mean():.1f} s")
    return paths
