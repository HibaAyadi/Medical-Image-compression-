"""File helpers shared by all scripts."""
import json
import os
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


def read_binary(path):
    """Any mask (NIfTI or NRRD) as a boolean array (value > 0)."""
    if str(path).lower().endswith((".nrrd", ".nhdr")):
        import nrrd
        d, _ = nrrd.read(str(path), index_order="F")
        return d > 0
    return np.asarray(nib.load(str(path)).dataobj) > 0


def read_label_mask(path, label=None):
    """Boolean mask of one label of a multilabel file; label=None means value > 0."""
    arr = np.asarray(nib.load(str(path)).dataobj)
    return arr > 0 if label is None else arr == label


def merge_masks(paths, shape):
    """Union of several masks; every mask must have the CT shape."""
    result = np.zeros(tuple(shape), dtype=bool)
    for p in paths:
        m = read_binary(p)
        if m.shape != tuple(shape):
            raise ValueError(f"mask shape {m.shape} != CT shape {tuple(shape)}: {p}")
        result |= m
    return result


def save_csv_atomic(rows, path, first_columns=()):
    """Write to a temp file, fsync, then replace: never leaves a half-written CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(rows))
    cols = [c for c in first_columns if c in df.columns]
    df = df[cols + [c for c in df.columns if c not in cols]]
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_csv(path, **kw):
    return pd.read_csv(path, dtype={"patient_id": str}, **kw)


def append_json_list(path, entry):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    items = json.loads(path.read_text()) if path.exists() else []
    items.append(entry)
    path.write_text(json.dumps(items, indent=2, default=str))


def find_nifti(path):
    """A tool may write a file or a folder; return the first NIfTI file or None."""
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.nii.gz"))
        return files[0] if files else None
    return path if path.exists() else None


def remove_path(path):
    path = Path(path)
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()
