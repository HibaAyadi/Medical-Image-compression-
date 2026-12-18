"""Central settings. Every script imports this file; change constants here only.

Nothing else in the repository may hard-code a path, a threshold or a margin value.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- locations
REPO_DIR = Path(__file__).resolve().parent
# data/<dataset>/ and models/<model>/ live inside the repo folder but their heavy content is git-ignored.
# Override with environment variables if the data sits elsewhere (a per-dataset override is also possible:
# PFE_DATA_WAW_TACE, PFE_DATA_MCT_LDIAG).
DATA_ROOT = Path(os.environ.get("PFE_DATA_ROOT", REPO_DIR / "data"))
MODELS_DIR = Path(os.environ.get("PFE_MODELS_DIR", REPO_DIR / "models"))
COMPARISON_DIR = Path(os.environ.get("PFE_COMPARISON_DIR", REPO_DIR / "comparisons"))

# ---------------------------------------------------------------- datasets
# Phase codes are shared by all datasets (the manifest column `phase` must use these integers).
PHASE_NAMES = {0: "native", 1: "arterial", 2: "portal_venous", 3: "delayed"}

DATASETS = {
    "waw_tace": dict(
        description="WAW-TACE: HCC multiphase CT, one phase per patient (214 patient-phase pairs)",
        liver_label_auto=5,      # TotalSegmentator 'total' multilabel output: 5 = liver
        liver_label_gt=None,     # None = ground-truth liver mask is binary (> 0)
        tumor_classes=("HCC",),
    ),
    "mct_ldiag": dict(
        description="MCT-LTDiag: four-phase liver tumor CT (verify classes and phase codes in notebook 02)",
        liver_label_auto=5,
        liver_label_gt=None,
        tumor_classes=("HCC", "ICC", "BCLM", "CRLM", "HH"),
    ),
}

# ---------------------------------------------------------------- inference
INFERENCE_TIMEOUT_S = 20 * 60     # one case is killed after this time (hang protection)
HEARTBEAT_S = 15                  # progress line interval while a case runs
GPU_POLL_S = 0.5                  # nvidia-smi polling interval for peak GPU memory
BBOX_PADDING_MM = 5.0             # padding added to the ground-truth tumor box in mode gt_tumor_bbox

# ---------------------------------------------------------------- evaluation
LIVER_LABEL_FALLBACK = 1
DIST_MARGIN_MM = 20               # margin around the liver box for the signed liver-surface distance
COMPUTE_DISTANCE = True           # signed distance of lesions to the liver surface (slower)
LOAD_CT_INTENSITY = True          # mean HU of each lesion versus the liver
GOOD_RECALL = 0.5                 # lesion status: missed (0), poor (< this), good (>= this)
SAVE_EVERY = 5
SIZE_BINS_MM = [0, 10, 20, 50, 100, float("inf")]   # equivalent diameter bins
LOC_INSIDE_MIN_FRAC = 0.9         # lesion location: inside the liver if >= this fraction of voxels is in the liver
LOC_OUTSIDE_MAX_FRAC = 0.1        # outside if <= this fraction, otherwise partial

# ---------------------------------------------------------------- margin study
MARGIN_GRID_MM = (0, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 40, 50)   # margins stored in the evaluation tables
MARGIN_MAX_MM = 60                # distances above this are stored as MARGIN_MAX_MM and flagged margin_capped
MARGIN_TARGETS = (0.90, 0.95, 0.99)   # fraction of lesions that must be fully covered

# ---------------------------------------------------------------- visualization
VIS_WINDOW = (50, 350)            # (level, width) in HU
VIS_GOOD_RECALL = 0.8             # lesion quality: good >= this, bad < VIS_BAD_RECALL, medium in between
VIS_BAD_RECALL = 0.3
VIS_SMALL_MM = 20                 # small < this equivalent diameter, large >= VIS_LARGE_MM
VIS_LARGE_MM = 50
VIS_N = 4                         # samples per category value
VIS_SEED = 42
VIS_CONTEXT_MM = 40               # minimum half-width of the crop around the lesion
