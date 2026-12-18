"""Per-pair evaluation. One implementation for every model and every input mode.

Returns three tables worth of rows:
  pair row        voxel-level overlap and error breakdown, liver size, HU reference, ROI volumes per margin
  lesion rows     one per ground-truth lesion: size, location, contrast, coverage, distance to prediction
  component rows  one per predicted connected component (TP or FP): size, location
"""
import numpy as np
import nibabel as nib

import config
from common.io_utils import read_binary
from common.lesions import equiv_diameter_mm, label_lesions
from scipy import ndimage
from evaluation import geometry, margin
from evaluation.metrics import dice_iou


def analyze_pair(case, pred_path):
    ct_img = case.load_ct_image()
    shape = tuple(ct_img.shape[:3])
    affine = ct_img.affine
    spacing = tuple(float(z) for z in ct_img.header.get_zooms()[:3])
    vox_mm3 = float(np.prod(spacing))
    vox_ml = vox_mm3 / 1000

    gt = case.load_gt_tumor(shape)
    pred = read_binary(pred_path)
    if pred.shape != shape:
        raise ValueError(f"prediction shape {pred.shape} != CT shape {shape}")
    liver, liver_src = case.liver_reference(shape)
    if liver is not None and not liver.any():
        liver, liver_src = None, "empty"
    has_liver = liver is not None

    box = sl = signed = wmin = wmax = None
    if has_liver:
        box, sl = geometry.crop_slices(liver, spacing, shape, config.DIST_MARGIN_MM)
        wmin, wmax = geometry.world_bounds(box, affine)
        if config.COMPUTE_DISTANCE:
            signed = geometry.signed_distance(liver[sl], spacing)

    ct, liver_hu_med, liver_hu_mean = None, np.nan, np.nan
    if config.LOAD_CT_INTENSITY:
        ct = ct_img.get_fdata(dtype=np.float32)
        if has_liver:
            lv = ct[liver & ~gt]
            if lv.size:
                liver_hu_med, liver_hu_mean = float(np.median(lv)), float(lv.mean())

    dmap, crop = margin.pred_distance_map(pred, spacing)

    dice, iou, ps, gs, tp = dice_iou(pred, gt)
    fn_mask = gt & ~pred
    fn_n = int(fn_mask.sum())
    rec = dict(patient_id=case.patient_id, phase=case.phase, phase_name=case.phase_name,
               tumor_class=case.tumor_class, error="", liver_ref_source=liver_src,
               orientation="".join(nib.aff2axcodes(affine)), spacing_x=spacing[0], spacing_y=spacing[1],
               slice_mm=round(spacing[2], 3), liver_ml=float(liver.sum() * vox_ml) if has_liver else np.nan,
               liver_hu_median=liver_hu_med, liver_hu_mean=liver_hu_mean,
               gt_voxels=gs, pred_voxels=ps, gt_ml=gs * vox_ml, pred_ml=ps * vox_ml,
               tp_voxels=tp, fp_voxels=ps - tp, fn_voxels=fn_n, dice=dice, iou=iou,
               recall=(tp / gs) if gs else np.nan, precision=(tp / ps) if ps else np.nan,
               gt_voxels_in_liver=int((gt & liver).sum()) if has_liver else np.nan,
               pred_voxels_in_liver=int((pred & liver).sum()) if has_liver else np.nan,
               fn_in_liver=int((fn_mask & liver).sum()) if has_liver else np.nan,
               fn_outside_liver=(fn_n - int((fn_mask & liver).sum())) if has_liver else np.nan)
    del fn_mask
    rec.update(margin.roi_volumes(dmap, vox_ml))

    # ---- ground-truth lesions
    lab, order = label_lesions(gt)
    objs = ndimage.find_objects(lab)
    les_out = []
    for lesion_id, k in enumerate(order, 1):
        slk = objs[k - 1]
        m = lab[slk] == k
        nv = int(m.sum())
        cov = int(pred[slk][m].sum())
        recall = cov / nv
        diam = equiv_diameter_mm(nv, vox_mm3)
        frac = float(liver[slk][m].mean()) if has_liver else np.nan
        coords = np.argwhere(m) + np.array([s.start for s in slk])
        d = dict(patient_id=case.patient_id, phase=case.phase, phase_name=case.phase_name,
                 tumor_class=case.tumor_class, lesion_id=lesion_id, voxels=nv, volume_ml=nv * vox_ml,
                 equiv_diameter_mm=diam, size_bin=geometry.size_bin_label(diam), covered_voxels=cov,
                 lesion_recall=recall, detected_any=bool(cov > 0), detected_good=bool(recall >= config.GOOD_RECALL),
                 status="missed" if cov == 0 else ("good" if recall >= config.GOOD_RECALL else "poor"),
                 frac_in_liver=frac, location_category=geometry.location_category(frac))
        d.update(geometry.lesion_geometry(coords, affine, wmin, wmax, sl, signed))
        if ct is not None:
            hu = ct[slk][m]
            d.update(lesion_hu_mean=float(hu.mean()), lesion_hu_std=float(hu.std()), delta_hu=float(hu.mean() - liver_hu_med))
        d.update(margin.lesion_margin_stats(margin.distances_at(coords, dmap, crop)))
        les_out.append(d)

    # ---- predicted components (TP or FP)
    plab, porder = label_lesions(pred)
    pobjs = ndimage.find_objects(plab)
    comp_out, fp_in_fp_comp = [], 0
    for comp_id, k in enumerate(porder, 1):
        slk = pobjs[k - 1]
        m = plab[slk] == k
        nv = int(m.sum())
        ov = int((gt[slk] & m).sum())
        diam = equiv_diameter_mm(nv, vox_mm3)
        frac = float(liver[slk][m].mean()) if has_liver else np.nan
        coords = np.argwhere(m) + np.array([s.start for s in slk])
        d = dict(patient_id=case.patient_id, phase=case.phase, phase_name=case.phase_name,
                 tumor_class=case.tumor_class, comp_id=comp_id, voxels=nv, volume_ml=nv * vox_ml,
                 equiv_diameter_mm=diam, size_bin=geometry.size_bin_label(diam),
                 kind="TP" if ov > 0 else "FP", overlap_gt_voxels=ov, frac_in_gt=ov / nv,
                 frac_in_liver=frac, location_category=geometry.location_category(frac))
        d.update(geometry.lesion_geometry(coords, affine, wmin, wmax, sl, signed))
        if ov == 0:
            fp_in_fp_comp += nv
        comp_out.append(d)

    rec.update(n_gt_lesions=len(order), n_lesions_missed=sum(d["status"] == "missed" for d in les_out),
               n_lesions_poor=sum(d["status"] == "poor" for d in les_out),
               n_lesions_good=sum(d["status"] == "good" for d in les_out),
               n_pred_components=len(porder), n_fp_components=sum(d["kind"] == "FP" for d in comp_out),
               fp_voxels_in_fp_components=int(fp_in_fp_comp),
               fp_voxels_in_tp_components=int(ps - tp - fp_in_fp_comp),
               required_margin_all_lesions_mm=max([d["dist_max_mm"] for d in les_out], default=np.nan))
    return rec, les_out, comp_out
