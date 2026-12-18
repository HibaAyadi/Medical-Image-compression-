"""Adapter for <DISPLAY NAME>. Copy of models/_template/model.py: edit the TODO(model) lines only.

Rules (see AGENTS.md): no metrics here, no paths outside self.weights_dir / raw_dir / log_path,
no hard-coded absolute paths. The adapter only turns (case, inputs) into a boolean tumor mask.
"""
from pathlib import Path

import numpy as np

from common.base_model import BaseModel
from common.cases import Case
from common.modes import ModeInputs


class Model(BaseModel):
    key = "TODO(model)"                    # must equal the folder name
    display_name = "TODO(model)"
    supported_modes = ("ct_only",)         # subset of common.modes.MODES
    # excluded_cases = frozenset({("waw_tace", "79", 1)})   # only for known hangs

    def load(self, device: str) -> None:
        """Load weights from self.weights_dir once per run (optional)."""

    def predict(self, case: Case, inputs: ModeInputs, raw_dir: Path, device: str, log_path: Path) -> np.ndarray:
        """Return a boolean array on the CT grid, True = tumor.
        case.ct_path is the CT; inputs.liver_mask / inputs.tumor_boxes hold the extra input of the mode."""
        raise NotImplementedError("TODO(model)")

    def software_info(self) -> dict:
        return {}
