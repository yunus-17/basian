# Pipeline Audit

Date: 2026-09-16

## Problems found

- `scripts/train.py` already used `dataset_safe`, but it did not verify that every split contained exactly the required seven class folders. That check is now explicit.
- `scripts/bayesian_optimization.py` trained against the old `dataset` directory. It now uses `dataset_safe` and explicitly validates the validation split.
- `scripts/duplicate_check.py` defaulted to the old `dataset` directory. Its default is now `dataset_safe`.
- `scripts/split_dataset.py` wrote newly created splits to the old `dataset` directory. Its output is now `dataset_safe`.
- The phase comparison scripts reported test metrics as validation metrics. They now run and print validation and test evaluation separately.
- `scripts/split_dataset_safe.py` intentionally reads the legacy `dataset` split in order to rebuild `dataset_safe`; this is an input to the conversion step, not a training or evaluation path.
- The pipeline uses YOLO11 classification weights (`yolo11n-cls.pt`, `yolo11s-cls.pt`, and `yolo11m-cls.pt`) and `model.train`/`model.val`; no object-detection model or detection label format was introduced.
- Existing files under `results/` were not deleted or modified.

## Dataset verified

Path used by the training and evaluation pipeline:

`D:\Gallstone_YOLO11_Project\dataset_safe`

Verified split counts:

- Train: 5,520 images
- Validation: 1,188 images
- Test: 1,590 images
- Total: 8,298 images

Each split contains exactly these seven class folders:

1. Adenomyomatosis
2. Carcinoma
3. Cholecystitis
4. Gallstones
5. Perforation
6. Polyps
7. Wall_Thickening

## Training and evaluation scripts

- `scripts/train.py`: baseline classification training, then separate validation and test evaluation.
- `scripts/compare_yolo_versions.py`: YOLO11n comparison training, then separate validation and test evaluation.
- `scripts/phase1_yolo11s.py`: YOLO11s training, then separate validation and test evaluation.
- `scripts/phase1_yolo11m.py`: YOLO11m training, then separate validation and test evaluation.
- `scripts/bayesian_optimization.py`: Optuna training trials and validation evaluation. It was not run.
- `scripts/predict.py`: single-image classification inference, not dataset evaluation.

Dataset preparation and diagnostics are handled by `scripts/split_dataset.py`, `scripts/split_dataset_safe.py`, `scripts/duplicate_check.py`, and `check_images.py`.

## Files changed

- `scripts/train.py`
- `scripts/bayesian_optimization.py`
- `scripts/duplicate_check.py`
- `scripts/split_dataset.py`
- `scripts/split_dataset_safe.py`
- `scripts/compare_yolo_versions.py`
- `scripts/phase1_yolo11m.py`
- `scripts/phase1_yolo11s.py`
- `pipeline_audit.md`

## Files not changed

- `scripts/predict.py`
- `check_images.py`
- Existing model weights and all existing files under `results/`
- `project_status.md`
- Dataset image files and class folders

## Recommended next training command

Run this from `D:\Gallstone_YOLO11_Project` after reviewing this audit:

```powershell
.\venv\Scripts\python.exe scripts\train.py
```

This starts the baseline YOLO11 classification training configured in `scripts/train.py`. Bayesian optimization remains intentionally deferred and was not started by this audit.
