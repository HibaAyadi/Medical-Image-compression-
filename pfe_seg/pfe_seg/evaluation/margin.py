"""Distance from the ground-truth tumor to the prediction, stored once so that the margin study never needs
the images or the model again.

Definition: a margin of m mm means dilating the predicted tumor by m mm (Euclidean distance between voxel
centres). A ground-truth voxel is covered at margin m if its distance to the nearest predicted voxel is <= m.
The margin needed to cover a lesion completely is therefore the largest such distance over the lesion voxels.
"""
import numpy as np
from scipy import ndimage

import config


def tag(m):
    return f"{m:g}".replace(".", "p")


COV_COLS = [f"cov_at_{tag(m)}mm" for m in config.MARGIN_GRID_MM]
ROI_COLS = [f"roi_ml_at_{tag(m)}mm" for m in config.MARGIN_GRID_MM]


def pred_distance_map(pred, spacing):
    """Distance (mm) to the nearest predicted voxel, computed inside the prediction box grown by MARGIN_MAX_MM.
    Returns (map float32, crop slices) or (None, None) when the prediction is empty."""
    if not pred.any():
        return None, None
    box = ndimage.find_objects(pred.astype(np.uint8))[0]
    crop = tuple(slice(max(0, b.start - int(np.ceil(config.MARGIN_MAX_MM / s))),
                       min(dim, b.stop + int(np.ceil(config.MARGIN_MAX_MM / s))))
                 for b, s, dim in zip(box, spacing, pred.shape))
    d = ndimage.distance_transform_edt(~pred[crop], sampling=spacing).astype(np.float32)
    return d, crop


def distances_at(coords, dmap, crop):
    """Distance of each voxel in coords (N, 3 global indices) to the prediction, capped at MARGIN_MAX_MM."""
    out = np.full(len(coords), config.MARGIN_MAX_MM, dtype=np.float32)
    if dmap is None:
        return out
    start = np.array([c.start for c in crop])
    stop = np.array([c.stop for c in crop])
    inside = np.all((coords >= start) & (coords < stop), axis=1)
    out[inside] = np.minimum(dmap[tuple((coords[inside] - start).T)], config.MARGIN_MAX_MM)
    return out


def lesion_margin_stats(d):
    """Columns stored per ground-truth lesion."""
    s = dict(dist_min_mm=float(d.min()), dist_p50_mm=float(np.percentile(d, 50)),
             dist_p90_mm=float(np.percentile(d, 90)), dist_p95_mm=float(np.percentile(d, 95)),
             dist_max_mm=float(d.max()), margin_capped=bool((d >= config.MARGIN_MAX_MM).any()))
    for m, col in zip(config.MARGIN_GRID_MM, COV_COLS):
        s[col] = float((d <= m + 1e-6).mean())
    return s


def roi_volumes(dmap, vox_ml):
    """Volume (mL) of the prediction dilated by each grid margin: the cost side of a margin."""
    if dmap is None:
        return {c: 0.0 for c in ROI_COLS}
    return {c: float((dmap <= m + 1e-6).sum() * vox_ml) for m, c in zip(config.MARGIN_GRID_MM, ROI_COLS)}
