"""Adapter for TotalSegmentator liver_lesions (TotalSegmentator task 'liver_lesions'). CT only: the task takes no liver mask or box."""
from pathlib import Path

import numpy as np

import config
from common.base_model import BaseModel
from common.cases import Case
from common.modes import ModeInputs
from common.totalseg_cli import KNOWN_HANGS, read_labels, run_totalseg


class Model(BaseModel):
    key = "totalseg_lesions"
    display_name = "TotalSegmentator liver_lesions"
    supported_modes = ("ct_only",)
    excluded_cases = KNOWN_HANGS
    task = "liver_lesions"
    tumor_labels = (1,)

    def predict(self, case: Case, inputs: ModeInputs, raw_dir: Path, device: str, log_path: Path) -> np.ndarray:
        raw = Path(raw_dir) / f"{case.stem}.nii.gz"
        run_totalseg(case.ct_path, raw, self.task, device, config.INFERENCE_TIMEOUT_S, log_path, self.weights_dir)
        return np.isin(read_labels(raw), self.tumor_labels)

    def software_info(self) -> dict:
        try:
            from importlib.metadata import version
            return {"TotalSegmentator": version("TotalSegmentator"), "task": self.task, "tumor_labels": list(self.tumor_labels)}
        except Exception:
            return {"task": self.task, "tumor_labels": list(self.tumor_labels)}
