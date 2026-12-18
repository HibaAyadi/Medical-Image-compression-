"""The ONLY place that builds result paths. Layout:

models/<model>/results/<dataset>/<input_mode>/
    inference/   predictions/<patient>_<phase>.nii.gz, raw/, logs/, inference_log.csv, run_info.json
    validation/  analysis_pairs.csv, analysis_lesions.csv, analysis_components.csv, reports/, margin/, figures/
"""
from dataclasses import dataclass
from pathlib import Path

import config


@dataclass(frozen=True)
class RunPaths:
    model: str
    dataset: str
    mode: str

    @property
    def model_dir(self) -> Path:
        return config.MODELS_DIR / self.model

    @property
    def weights_dir(self) -> Path:
        return self.model_dir / "weights"

    @property
    def run_dir(self) -> Path:
        return self.model_dir / "results" / self.dataset / self.mode

    # ---- inference side
    @property
    def inference_dir(self) -> Path:
        return self.run_dir / "inference"

    @property
    def predictions_dir(self) -> Path:
        return self.inference_dir / "predictions"

    @property
    def raw_dir(self) -> Path:
        return self.inference_dir / "raw"

    @property
    def logs_dir(self) -> Path:
        return self.inference_dir / "logs"

    @property
    def inference_log(self) -> Path:
        return self.inference_dir / "inference_log.csv"

    @property
    def run_info(self) -> Path:
        return self.inference_dir / "run_info.json"

    # ---- validation side
    @property
    def validation_dir(self) -> Path:
        return self.run_dir / "validation"

    @property
    def pairs_csv(self) -> Path:
        return self.validation_dir / "analysis_pairs.csv"

    @property
    def lesions_csv(self) -> Path:
        return self.validation_dir / "analysis_lesions.csv"

    @property
    def components_csv(self) -> Path:
        return self.validation_dir / "analysis_components.csv"

    @property
    def reports_dir(self) -> Path:
        return self.validation_dir / "reports"

    @property
    def margin_dir(self) -> Path:
        return self.validation_dir / "margin"

    @property
    def figures_dir(self) -> Path:
        return self.validation_dir / "figures"

    def prediction(self, case) -> Path:
        return self.predictions_dir / f"{case.stem}.nii.gz"


def existing_runs(dataset=None, models=None, modes=None):
    """RunPaths of every run that has an inference log on disk (optionally filtered)."""
    out = []
    if not config.MODELS_DIR.exists():
        return out
    for mdir in sorted(p for p in config.MODELS_DIR.iterdir() if p.is_dir() and not p.name.startswith("_")):
        if models and mdir.name not in models:
            continue
        rdir = mdir / "results"
        if not rdir.exists():
            continue
        for ddir in sorted(p for p in rdir.iterdir() if p.is_dir()):
            if dataset and ddir.name != dataset:
                continue
            for modedir in sorted(p for p in ddir.iterdir() if p.is_dir()):
                if modes and modedir.name not in modes:
                    continue
                rp = RunPaths(mdir.name, ddir.name, modedir.name)
                if rp.inference_log.exists():
                    out.append(rp)
    return out
