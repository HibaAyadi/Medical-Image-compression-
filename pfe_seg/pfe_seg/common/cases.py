"""Standard manifest (data/<dataset>/manifest.csv) and the Case object every script uses.

Required columns: patient_id, phase (int, see config.PHASE_NAMES), ct_path, tumor_mask_paths ('|' separated),
tumor_class. Optional: liver_gt_path, liver_auto_path, liver_auto_generator.
Paths are relative to data/<dataset>/ (absolute paths also work). CT and masks: NIfTI on the same voxel grid.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import nibabel as nib
import pandas as pd

import config
from common.io_utils import merge_masks, read_label_mask

REQUIRED_COLUMNS = ("patient_id", "phase", "ct_path", "tumor_mask_paths", "tumor_class")
OPTIONAL_COLUMNS = ("liver_gt_path", "liver_auto_path", "liver_auto_generator")


def dataset_root(name):
    if name not in config.DATASETS:
        raise KeyError(f"unknown dataset {name!r}; add it to config.DATASETS (known: {list(config.DATASETS)})")
    env = os.environ.get(f"PFE_DATA_{name.upper()}")
    return Path(env) if env else config.DATA_ROOT / name


def manifest_path(name):
    return dataset_root(name) / "manifest.csv"


def _opt_path(root, value):
    if value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() in ("", "nan"):
        return None
    p = Path(str(value).strip())
    return p if p.is_absolute() else root / p


@dataclass
class Case:
    dataset: str
    patient_id: str
    phase: int
    tumor_class: str
    ct_path: Path
    tumor_paths: List[Path]
    liver_gt_path: Optional[Path] = None
    liver_auto_path: Optional[Path] = None
    liver_auto_generator: str = ""

    @property
    def key(self):
        return (self.patient_id, self.phase)

    @property
    def stem(self):
        return f"{self.patient_id}_{self.phase}"

    @property
    def phase_name(self):
        return config.PHASE_NAMES.get(self.phase, f"phase{self.phase}")

    def load_ct_image(self):
        return nib.load(str(self.ct_path))

    def load_gt_tumor(self, shape):
        return merge_masks(self.tumor_paths, shape)

    def _liver(self, path, label, shape):
        if path is None or not Path(path).exists():
            return None
        m = read_label_mask(path, label)
        if m.shape != tuple(shape):
            raise ValueError(f"liver mask shape {m.shape} != CT shape {tuple(shape)}: {path}")
        return m

    def liver_gt(self, shape):
        return self._liver(self.liver_gt_path, config.DATASETS[self.dataset]["liver_label_gt"], shape)

    def liver_auto(self, shape):
        return self._liver(self.liver_auto_path, config.DATASETS[self.dataset]["liver_label_auto"], shape)

    def liver_reference(self, shape):
        """Liver used for the location analysis: ground truth if the dataset has it, else the automatic mask.
        Returns (mask or None, source) with source in {"ground_truth", "automatic", "none"}."""
        m = self.liver_gt(shape)
        if m is not None:
            return m, "ground_truth"
        m = self.liver_auto(shape)
        if m is not None:
            return m, "automatic"
        return None, "none"


def load_manifest_df(dataset):
    path = manifest_path(dataset)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Build it with notebooks/ for {dataset} (see docs/OUTPUT_SCHEMA.md).")
    df = pd.read_csv(path, dtype={"patient_id": str})
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} lacks required columns {missing}")
    df["phase"] = df["phase"].astype(int)
    return df


def load_cases(dataset, only=None):
    """All cases of a dataset. `only` = optional set of (patient_id, phase) keys."""
    root = dataset_root(dataset)
    df = load_manifest_df(dataset)
    cases = []
    for r in df.to_dict("records"):
        c = Case(dataset=dataset, patient_id=str(r["patient_id"]), phase=int(r["phase"]),
                 tumor_class=str(r["tumor_class"]), ct_path=_opt_path(root, r["ct_path"]),
                 tumor_paths=[_opt_path(root, p) for p in str(r["tumor_mask_paths"]).split("|") if p.strip()],
                 liver_gt_path=_opt_path(root, r.get("liver_gt_path")),
                 liver_auto_path=_opt_path(root, r.get("liver_auto_path")),
                 liver_auto_generator="" if pd.isna(r.get("liver_auto_generator", "")) else str(r.get("liver_auto_generator", "")))
        if only is None or c.key in only:
            cases.append(c)
    return cases


def validate_manifest(dataset, check_shapes=False):
    """Returns a list of problems (empty list = manifest is usable). Prints a short summary."""
    problems = []
    try:
        df = load_manifest_df(dataset)
    except Exception as e:
        return [str(e)]
    if df.duplicated(["patient_id", "phase"]).any():
        problems.append("duplicated (patient_id, phase) rows")
    bad_phase = sorted(set(df.phase) - set(config.PHASE_NAMES))
    if bad_phase:
        problems.append(f"phase codes not in config.PHASE_NAMES: {bad_phase}")
    unknown = sorted(set(df.tumor_class.astype(str)) - set(config.DATASETS[dataset]["tumor_classes"]))
    if unknown:
        problems.append(f"tumor_class values not in config.DATASETS[{dataset!r}]['tumor_classes']: {unknown}")
    n_missing = 0
    for c in load_cases(dataset):
        files = [c.ct_path, *c.tumor_paths]
        if any(p is None or not Path(p).exists() for p in files):
            n_missing += 1
            continue
        if check_shapes:
            shape = nib.load(str(c.ct_path)).shape[:3]
            try:
                c.load_gt_tumor(shape)
                c.liver_reference(shape)
            except ValueError as e:
                problems.append(f"{c.stem}: {e}")
    if n_missing:
        problems.append(f"{n_missing} cases have a missing CT or tumor mask file")
    print(f"{dataset}: {len(df)} pairs | patients {df.patient_id.nunique()} | phases {sorted(df.phase.unique())} "
          f"| classes {sorted(df.tumor_class.unique())} | problems {len(problems)}")
    return problems
