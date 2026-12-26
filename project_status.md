# Gallstone YOLO11 Project Status

Date: 2026-08-30

## 1. Project Goal
Build a gallbladder disease classification system from ultrasound images using YOLO11 classification models.

Main objectives:
- Compare YOLO11n, YOLO11s, YOLO11m, YOLO11l, and YOLO11x
- Keep the same dataset split and settings for fair comparison
- Record validation and test metrics
- Review at least 5 recent research papers
- Apply only verified paper-inspired strategies
- Select the best model + strategy combination
- Perform Bayesian optimization only after the best model is selected
- Compare final results with the reference paper and literature

## 2. Dataset Status
Completed:
- Dataset downloaded
- Extra unwanted class folder removed for the final 7-class experiment
- Final 7 disease classes selected
- Dataset organized into class folders
- Train/valid/test split completed
- YOLO reported dataset counts:
  - Train: 5807 images
  - Validation: 1241 images
  - Test: 1250 images
- No corrupt images reported in the latest scan

Classes used:
1. Adenomyomatosis
2. Carcinoma
3. Cholecystitis
4. Gallstones
5. Perforation
6. Polyps
7. Wall_Thickening

## 3. Baseline Training Status
Completed:
- YOLO11n-cls training was already performed
- Final validation Top-1 accuracy: 100%
- Final validation Top-5 accuracy: 100%
- Final test Top-1 accuracy: 100%
- Final test Top-5 accuracy: 100%
- Training time: approximately 94.93 minutes on CPU
- Best model saved at:
  - D:\Gallstone_YOLO11_Project\results\phase1_yolo_comparison\yolo11n_10epochs\weights\best.pt

Important note:
- The 100% accuracy is suspicious and must be checked carefully for data leakage or duplicate images before assuming the model is truly excellent.
- External image prediction was once wrong for a downloaded internet image, so generalization to unseen images is not guaranteed.

## 4. Prediction Status
Completed:
- predict.py created
- Testing on individual images was performed
- One external image was incorrectly predicted as Perforation

This shows that even a model with high internal accuracy may still generalize poorly to truly unseen images.

## 5. Bayesian Optimization Status
Paused / not the next major step.

Correct status according to project plan:
- Bayesian optimization should happen only after:
  1. YOLO11 version comparison
  2. Literature-inspired strategy testing
  3. Best model/strategy selection

Therefore, Bayesian optimization is currently NOT the next step.

## 6. Phase 1: YOLO11 Version Comparison Status
Current status:
- YOLO11n comparison experiment completed
- Remaining models not yet run:
  - YOLO11s-cls
  - YOLO11m-cls
  - YOLO11l-cls
  - YOLO11x-cls

Controlled settings to use for fairness:
- Epochs: 10
- Image size: 224
- Batch size: 16
- Pretrained: True
- Same dataset
- Same train/valid/test split
- Same evaluation procedure

## 7. Data Leakage / Duplicate Check Status
Current verified result:
- Exact duplicate cross-split files: 0
- This means there are no identical image files copied into multiple splits.
- However, near-duplicate candidate pairs were detected: 1660 cross-split candidates at threshold 2.
- This is a serious warning sign for source-level leakage, patient-level repetition, or very similar ultrasound scans spread across train/valid/test.

Files involved:
- D:\Gallstone_YOLO11_Project\scripts\duplicate_check.py

Purpose:
- Check for exact duplicate images across splits
- Inspect possible leakage risk
- Determine whether the current train/valid/test split is safe

## 8. Split Dataset Review Status
Reviewed:
- The split logic in D:\Gallstone_YOLO11_Project\scripts\split_dataset.py randomly shuffles images within each class and then copies them into train/valid/test.
- This is acceptable only if all images are independent and unique.
- If the source dataset contains repeated scans, near-identical frames, or same patient images, a random split can still leak information across sets.

Important conclusion:
- Exact duplicate leakage is not found
- But near-duplicate leakage risk is significant and should be treated as an active issue
- The project should not continue with the remaining YOLO11 versions until this risk is investigated and the split is made safer

## 9. Literature Review Status
Not started yet.

Pending tasks:
- Review at least 5 recent relevant papers
- Extract only verified information from the papers
- Build a literature comparison table
- Identify strategies that can be tested in this project

## 10. Phase 3: Strategy Experiments Status
Not started yet.

Will begin only after:
- Phase 1 fair comparison is complete
- Best-performing baseline model is selected
- Literature-backed strategies are selected

## 11. Phase 5: Bayesian Optimization Status
Not started yet.

This is intentionally paused until the model/strategy selection stage is complete.

## 12. Current Work Priority
Current priority order:
1. Check dataset leakage / duplicate images
2. Review split_dataset.py
3. If dataset is clean, run remaining YOLO11 versions (s, m, l, x)
4. Build Phase 1 comparison table
5. Do literature review
6. Test paper-inspired strategies
7. Select best model/strategy
8. Perform Bayesian optimization on the winner only
9. Final evaluation and comparison

## 13. Completed Files in Project
- D:\Gallstone_YOLO11_Project\scripts\split_dataset.py
- D:\Gallstone_YOLO11_Project\scripts\train.py
- D:\Gallstone_YOLO11_Project\scripts\predict.py
- D:\Gallstone_YOLO11_Project\scripts\bayesian_optimization.py
- D:\Gallstone_YOLO11_Project\scripts\compare_yolo_versions.py
- D:\Gallstone_YOLO11_Project\scripts\duplicate_check.py
- D:\Gallstone_YOLO11_Project\project_status.md

## 14. Current Conclusion
The project is not yet complete, and it must not jump to Bayesian optimization. The project is correctly in the leakage-checking stage before continuing to the comparison of the remaining YOLO11 variants.

This is the correct and safe next stage.
