"""Input modes: what a model receives. The mode is part of every result path and every result table."""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import config

# autonomy: "automatic" = nothing but the CT (or a mask the pipeline generated itself) is given;
#           "assisted"  = information that comes from the ground truth / a human is given.
MODES = {
    "ct_only": dict(autonomy="automatic", needs=(),
                    description="CT volume only"),
    "auto_liver_mask": dict(autonomy="automatic", needs=("liver_auto",),
                            description="CT + automatically generated liver mask (generator named in the manifest)"),
    "gt_liver_mask": dict(autonomy="assisted", needs=("liver_gt",),
                          description="CT + ground-truth liver mask"),
    "gt_tumor_bbox": dict(autonomy="assisted", needs=("tumor_gt",),
                          description="CT + manually provided tumor bounding box (one box per ground-truth lesion)"),
}


class MissingInput(Exception):
    """The dataset does not provide what this mode needs for this case (not a model failure)."""


@dataclass
class ModeInputs:
    mode: str
    liver_mask: Optional[np.ndarray] = None       # bool array on the CT grid (modes auto_liver_mask, gt_liver_mask)
    liver_source: str = ""                        # "automatic" or "ground_truth"
    tumor_boxes: Optional[list] = None            # list of (x0, x1, y0, y1, z0, z1), voxel indices, end exclusive
    bbox_padding_mm: float = 0.0


def autonomy(mode):
    return MODES[mode]["autonomy"]


def build_inputs(case, mode, ct_img):
    from common.lesions import boxes_from_mask
    shape = tuple(ct_img.shape[:3])
    if mode not in MODES:
        raise ValueError(f"unknown input mode {mode!r}; valid: {list(MODES)}")
    if mode == "ct_only":
        return ModeInputs(mode)
    if mode == "auto_liver_mask":
        m = case.liver_auto(shape)
        if m is None:
            raise MissingInput("no automatic liver mask in the manifest for this case")
        return ModeInputs(mode, liver_mask=m, liver_source="automatic")
    if mode == "gt_liver_mask":
        m = case.liver_gt(shape)
        if m is None:
            raise MissingInput("this dataset has no ground-truth liver mask for this case")
        return ModeInputs(mode, liver_mask=m, liver_source="ground_truth")
    spacing = tuple(float(z) for z in ct_img.header.get_zooms()[:3])
    gt = case.load_gt_tumor(shape)
    return ModeInputs(mode, tumor_boxes=boxes_from_mask(gt, spacing, config.BBOX_PADDING_MM),
                      bbox_padding_mm=config.BBOX_PADDING_MM)
