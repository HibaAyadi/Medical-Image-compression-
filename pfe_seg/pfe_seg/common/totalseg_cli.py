"""Runs the TotalSegmentator CLI in its own process group so that a hang can really be killed.
Shared by every TotalSegmentator-based model (totalseg_lesions, totalseg_vessels, ...)."""
import os
import shutil
import signal
import subprocess
from pathlib import Path

import numpy as np
import nibabel as nib

from common.io_utils import find_nifti

KNOWN_HANGS = frozenset({("waw_tace", "79", 1)})


def run_totalseg(ct_path, out_path, task, device, timeout_s, log_path, weights_dir, extra_args=()):
    exe = shutil.which("TotalSegmentator")
    if exe is None:
        raise RuntimeError("TotalSegmentator command not found (is the venv activated?)")
    out_path, log_path = Path(out_path), Path(log_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    Path(weights_dir).mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["nnUNet_n_proc_preprocessing"] = "0"
    env["TOTALSEG_HOME_DIR"] = str(weights_dir)       # weights are cached inside the model folder

    cmd = [exe, "-i", str(ct_path), "-o", str(out_path), "--task", task, "--ml", "-d", device, *extra_args]
    with open(log_path, "w") as log:
        log.write("CMD: " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise TimeoutError(f"timed out after {timeout_s}s")
    if proc.returncode != 0:
        tail = " | ".join(log_path.read_text().strip().splitlines()[-3:])
        raise RuntimeError(f"TotalSegmentator exited with code {proc.returncode}: {tail}")


def read_labels(out_path):
    f = find_nifti(out_path)
    if f is None:
        raise FileNotFoundError(f"No prediction produced at {out_path}")
    return np.asarray(nib.load(str(f)).dataobj)
