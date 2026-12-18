"""The ONLY implementation of the overlap metrics. Do not re-implement Dice or IoU anywhere else."""
import numpy as np


def dice_iou(pred, gt):
    """Returns dice, iou, predicted voxels, ground-truth voxels, true-positive voxels."""
    p, g = pred > 0, gt > 0
    tp = int(np.logical_and(p, g).sum())
    ps, gs = int(p.sum()), int(g.sum())
    union = ps + gs - tp
    dice = (2.0 * tp) / (ps + gs) if (ps + gs) > 0 else 1.0
    iou = tp / union if union > 0 else 1.0
    return float(dice), float(iou), ps, gs, tp
