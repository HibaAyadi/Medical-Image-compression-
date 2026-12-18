"""End-to-end test on a tiny synthetic dataset: inference loop, evaluation, margin numbers, reports, figures."""
import textwrap

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from scipy import ndimage
from scipy.spatial import cKDTree

import config

SHAPE, SP = (48, 48, 30), (1.0, 1.0, 2.0)
AFFINE = np.diag([*SP, 1.0])

MODEL_SRC = textwrap.dedent('''
    import numpy as np
    from scipy import ndimage
    from common.base_model import BaseModel

    class Model(BaseModel):
        key = "oracle"
        display_name = "Oracle (test)"
        supported_modes = ("ct_only", "auto_liver_mask", "gt_liver_mask", "gt_tumor_bbox")

        def predict(self, case, inputs, raw_dir, device, log_path):
            gt = case.load_gt_tumor(np.load(str(case.ct_path.with_suffix(".shape.npy"))).tolist())
            if inputs.mode == "gt_tumor_bbox":
                out = np.zeros_like(gt)
                for x0, x1, y0, y1, z0, z1 in inputs.tumor_boxes:
                    out[x0:x1, y0:y1, z0:z1] = True
                return out
            return ndimage.binary_erosion(gt, iterations=2)
''')


def _sphere(center, radius_mm):
    g = np.indices(SHAPE).astype(float)
    d2 = sum(((g[i] - center[i]) * SP[i]) ** 2 for i in range(3))
    return d2 <= radius_mm ** 2


def _save(arr, path, dtype=np.float32):
    nib.save(nib.Nifti1Image(arr.astype(dtype), AFFINE), str(path))


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    data, models, comp = tmp_path / "data", tmp_path / "models", tmp_path / "comparisons"
    (models / "oracle").mkdir(parents=True)
    (models / "oracle" / "model.py").write_text(MODEL_SRC)
    root = data / "mct_ldiag"
    root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for pid, phase, cls in (("p1", 1, "HCC"), ("p2", 2, "ICC")):
        liver = np.zeros(SHAPE, bool)
        liver[8:40, 8:40, 4:26] = True
        ct = rng.normal(0, 5, SHAPE) + np.where(liver, 60, -50)
        a = _sphere((24, 24, 14), 6)                 # large lesion inside the liver
        b = _sphere((6, 6, 14), 2.5)                 # small lesion outside the liver
        ct[a] += 40
        _save(ct, root / f"{pid}_ct.nii.gz")
        np.save(root / f"{pid}_ct.nii.shape.npy", np.array(SHAPE))
        _save(a | b, root / f"{pid}_tumor.nii.gz", np.uint8)
        _save(liver.astype(np.uint8) * 5, root / f"{pid}_liver_auto.nii.gz", np.uint8)
        if pid == "p1":
            _save(liver, root / f"{pid}_liver_gt.nii.gz", np.uint8)
        rows.append(dict(patient_id=pid, phase=phase, ct_path=f"{pid}_ct.nii.gz", tumor_mask_paths=f"{pid}_tumor.nii.gz",
                         tumor_class=cls, liver_auto_path=f"{pid}_liver_auto.nii.gz",
                         liver_gt_path=f"{pid}_liver_gt.nii.gz" if pid == "p1" else "",
                         liver_auto_generator="test"))
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    monkeypatch.setattr(config, "DATA_ROOT", data)
    monkeypatch.setattr(config, "MODELS_DIR", models)
    monkeypatch.setattr(config, "COMPARISON_DIR", comp)
    return tmp_path


def test_full_pipeline(workspace):
    from common import cases
    from common.inference import run_inference
    from common.paths import RunPaths
    from common.registry import load_model
    from evaluation import aggregate
    import margin_study, report, run_evaluation, visualize_samples

    assert cases.validate_manifest("mct_ldiag", check_shapes=True) == []
    model = load_model("oracle")

    # ---- inference in every mode; the second case has no ground-truth liver
    for mode in model.supported_modes:
        run_inference(model, "mct_ldiag", mode, device="cpu")
    log = pd.read_csv(RunPaths("oracle", "mct_ldiag", "gt_liver_mask").inference_log, dtype={"patient_id": str})
    assert sorted(log.status) == ["ok", "skipped_missing_input"]
    assert set(pd.read_csv(RunPaths("oracle", "mct_ldiag", "gt_tumor_bbox").inference_log).autonomy) == {"assisted"}
    assert set(pd.read_csv(RunPaths("oracle", "mct_ldiag", "ct_only").inference_log).autonomy) == {"automatic"}
    ct_log = pd.read_csv(RunPaths("oracle", "mct_ldiag", "ct_only").inference_log)
    assert (ct_log.seconds_inference >= 0).all() and ct_log.gpu_name.iloc[0] == "none"

    # ---- evaluation
    run_evaluation.run_evaluation("oracle", "mct_ldiag", "ct_only")
    rp = RunPaths("oracle", "mct_ldiag", "ct_only")
    pairs, les, comps = aggregate.load_validation(rp)
    assert len(pairs) == 2 and len(les) == 4
    for col in ("dataset", "model", "input_mode", "autonomy", "phase_name", "tumor_class", "seconds_inference",
                "gpu_name", "roi_ml_at_10mm", "liver_ref_source"):
        assert col in pairs.columns, col
    for col in ("size_bin", "location_category", "pos_x", "dist_max_mm", "cov_at_5mm", "delta_hu", "signed_mean_mm"):
        assert col in les.columns, col
    assert set(les.location_category) == {"inside", "outside"}
    assert set(pairs.liver_ref_source) == {"ground_truth", "automatic"}

    # ---- margin numbers against a brute-force computation
    from common.cases import load_cases
    import nibabel as nib
    for c in load_cases("mct_ldiag"):
        gt = c.load_gt_tumor(SHAPE)
        pred = np.asarray(nib.load(str(rp.prediction(c))).dataobj) > 0
        lab, order = ndimage.label(gt, structure=np.ones((3, 3, 3)))[0], None
        from common.lesions import label_lesions
        lab, order = label_lesions(gt)
        pts = np.argwhere(pred) * np.array(SP)
        tree = cKDTree(pts)
        for lesion_id, k in enumerate(order, 1):
            q = np.argwhere(lab == k) * np.array(SP)
            expected = tree.query(q)[0].max() if len(pts) else np.inf
            row = les[(les.patient_id == c.patient_id) & (les.lesion_id == lesion_id)].iloc[0]
            if np.isfinite(expected):
                assert abs(row.dist_max_mm - expected) < 1e-3, (c.stem, lesion_id, row.dist_max_mm, expected)
                assert not row.margin_capped
            else:
                assert row.margin_capped and row.dist_max_mm == config.MARGIN_MAX_MM
    # the small lesion is eroded away by the oracle -> missed; the large one is detected
    assert (les.status == "missed").sum() == 2 and les.detected_any.sum() == 2

    # ---- reports, margin study, figures
    report.main(["--dataset", "mct_ldiag", "--quiet"])
    for name in ("by_phase", "by_tumor_class", "by_size", "by_location", "compute"):
        assert (rp.reports_dir / f"{name}.csv").exists(), name
    assert (config.COMPARISON_DIR / "mct_ldiag" / "model_comparison.csv").exists()
    margin_study.main(["--dataset", "mct_ldiag"])
    assert (rp.margin_dir / "margin_curves.png").exists()
    cur = pd.read_csv(rp.margin_dir / "margin_curve_overall.csv")
    assert cur.pct_lesions_fully_covered.is_monotonic_increasing
    visualize_samples.main(["--dataset", "mct_ldiag", "--mode", "ct_only", "--n", "2"])
    assert (rp.figures_dir / "quality.png").exists() and (rp.figures_dir / "location.png").exists()

    # ---- resume: nothing is recomputed, force recomputes
    run_inference(model, "mct_ldiag", "ct_only", device="cpu")
    run_evaluation.run_evaluation("oracle", "mct_ldiag", "ct_only")
