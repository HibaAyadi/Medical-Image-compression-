"""Lesion labelling shared by evaluation, visualization and the bounding-box input mode.

Lesion ids are defined ONCE here: connected components (26-connectivity) sorted by size, largest = 1.
"""
import numpy as np
from scipy import ndimage

STRUCT = np.ones((3, 3, 3), dtype=bool)


def label_lesions(mask):
    """Returns (label image, order) where order[i] is the label value of lesion id i + 1."""
    lab, n = ndimage.label(mask, structure=STRUCT)
    if n == 0:
        return lab, []
    sizes = np.bincount(lab.ravel())[1:]
    order = sorted(range(1, n + 1), key=lambda k: (-int(sizes[k - 1]), k))
    return lab, order


def equiv_diameter_mm(n_voxels, voxel_mm3):
    return (6.0 * n_voxels * voxel_mm3 / np.pi) ** (1.0 / 3.0)


def boxes_from_mask(mask, spacing, padding_mm=0.0):
    """One bounding box per lesion, padded by padding_mm, as (x0, x1, y0, y1, z0, z1)."""
    lab, order = label_lesions(mask)
    objs = ndimage.find_objects(lab)
    boxes = []
    for k in order:
        sl = objs[k - 1]
        b = []
        for s, sp, dim in zip(sl, spacing, mask.shape):
            pad = int(np.ceil(padding_mm / sp))
            b += [max(0, s.start - pad), min(dim, s.stop + pad)]
        boxes.append(tuple(b))
    return boxes
