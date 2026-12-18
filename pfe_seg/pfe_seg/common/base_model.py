"""Interface every model adapter must implement. The runner, the evaluation and the reports never change
when a model is added: only a new folder models/<key>/ is created (see AGENTS.md)."""
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

import config
from common.cases import Case
from common.modes import ModeInputs


class BaseModel(ABC):
    key: str = ""                 # must equal the folder name models/<key>/
    display_name: str = ""
    supported_modes: tuple = ("ct_only",)
    excluded_cases: frozenset = frozenset()    # {(dataset, patient_id, phase)} known to hang or crash

    def __init__(self):
        self.weights_dir = config.MODELS_DIR / self.key / "weights"

    def load(self, device: str) -> None:
        """Load weights once per run (optional). Weights live in self.weights_dir."""

    @abstractmethod
    def predict(self, case: Case, inputs: ModeInputs, raw_dir: Path, device: str, log_path: Path) -> np.ndarray:
        """Return a boolean array, True where the model predicts TUMOR, on the voxel grid of the CT
        (same shape as the CT). Model-native files go to raw_dir; tool logs go to log_path.
        Which tumor labels count as tumor is decided here and documented in models/<key>/README.md."""

    def software_info(self) -> dict:
        """Versions or settings worth recording (checkpoint name, patch size, ...)."""
        return {}
