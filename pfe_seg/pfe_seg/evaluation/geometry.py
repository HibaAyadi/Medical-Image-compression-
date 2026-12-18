"""Size and location descriptors of a lesion relative to the liver."""
import numpy as np
import nibabel as nib
from scipy import ndimage

import config


def size_bin_label(d_mm):
    bins = config.SIZE_BINS_MM
    for lo, hi in zip(bins[:-1], bins[1:]):
        if lo <= d_mm < hi:
            return f">={lo:g}mm" if hi == float("inf") else f"{lo:g}-{hi:g}mm"
    return "unknown"


def size_bin_order():
    bins = config.SIZE_BINS_MM
    return [f">={lo:g}mm" if hi == float("inf") else f"{lo:g}-{hi:g}mm" for lo, hi in zip(bins[:-1], bins[1:])]


def location_category(frac_in_liver):
    if frac_in_liver is None or np.isnan(frac_in_liver):
        return "unknown"
    if frac_in_liver >= config.LOC_INSIDE_MIN_FRAC:
        return "inside"
    if frac_in_liver <= config.LOC_OUTSIDE_MAX_FRAC:
        return "outside"
    return "partial"


def crop_slices(liver, spacing, shape, margin_mm):
    """Liver bounding box, and the same box grown by margin_mm (area where the signed distance is computed)."""
    box = ndimage.find_objects(liver.astype(np.uint8))[0]
    sl = tuple(slice(max(0, b.start - int(np.ceil(margin_mm / s))), min(dim, b.stop + int(np.ceil(margin_mm / s))))
               for b, s, dim in zip(box, spacing, shape))
    return box, sl


def world_bounds(box, affine):
    """Liver bounding box corners in world (RAS+) coordinates: returns (min, max) per world axis."""
    corners = np.array([[b.start if i == 0 else b.stop - 1 for i, b in zip(idx, box)]
                        for idx in np.ndindex(2, 2, 2)], dtype=float)
    w = nib.affines.apply_affine(affine, corners)
    return w.min(0), w.max(0)


def signed_distance(liver_crop, spacing):
    """Signed distance to the liver surface in mm: negative inside the liver, positive outside."""
    d_out = ndimage.distance_transform_edt(~liver_crop, sampling=spacing)
    d_in = ndimage.distance_transform_edt(liver_crop, sampling=spacing)
    return (d_out - d_in).astype(np.float32)


def lesion_geometry(coords, affine, wmin, wmax, sl_crop, signed):
    """coords: (N, 3) voxel indices of one lesion or component. Position is relative to the liver bounding box:
    pos_x 0 = patient left, 1 = patient right; pos_y 0 = posterior, 1 = anterior; pos_z 0 = inferior, 1 = superior
    (RAS+ world axes; values outside 0..1 mean the lesion is outside the box)."""
    cen = coords.mean(0)
    world = nib.affines.apply_affine(affine, cen)
    out = dict(cen_i=cen[0], cen_j=cen[1], cen_k=cen[2], world_x=world[0], world_y=world[1], world_z=world[2],
               pos_x=np.nan, pos_y=np.nan, pos_z=np.nan,
               signed_mean_mm=np.nan, signed_min_mm=np.nan, signed_max_mm=np.nan)
    if wmin is not None:
        rel = (world - wmin) / np.maximum(wmax - wmin, 1e-6)
        out.update(pos_x=rel[0], pos_y=rel[1], pos_z=rel[2])
    if signed is not None:
        r = coords - np.array([s.start for s in sl_crop])
        valid = np.all((r >= 0) & (r < np.array(signed.shape)), axis=1)
        if valid.any():
            v = signed[tuple(r[valid].T)]
            out.update(signed_mean_mm=float(v.mean()), signed_min_mm=float(v.min()), signed_max_mm=float(v.max()))
    return out
