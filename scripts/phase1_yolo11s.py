from ultralytics import YOLO
import time

# ==================================================
# PHASE 1 - YOLO11 VERSION COMPARISON
# EXPERIMENT: YOLO11s
# ==================================================

MODEL_NAME = "yolo11s-cls.pt"
EXPERIMENT_NAME = "yolo11s_10epochs"
DATASET_PATH = r"D:\Gallstone_YOLO11_Project\dataset_safe"
PROJECT_PATH = r"D:\Gallstone_YOLO11_Project\results\phase1_yolo_comparison"

start_time = time.time()
print("\nStarting experiment:", EXPERIMENT_NAME)

model = YOLO(MODEL_NAME)
model.train(
    data=DATASET_PATH,
    epochs=10,
    imgsz=224,
    batch=16,
    project=PROJECT_PATH,
    name=EXPERIMENT_NAME,
    exist_ok=True
)

training_time = time.time() - start_time
print("\nTraining completed!")
print("Training time (minutes):", training_time / 60)

best_model_path = PROJECT_PATH + "\\" + EXPERIMENT_NAME + "\\weights\\best.pt"
print("\nLoading best model:")
print(best_model_path)

best_model = YOLO(best_model_path)
val_metrics = best_model.val(
    data=DATASET_PATH,
    split="val"
)
test_metrics = best_model.val(
    data=DATASET_PATH,
    split="test"
)

print("\n==========================================")
print("        PHASE 1 FINAL RESULT")
print("==========================================")
print("Model:", MODEL_NAME)
print("Epochs: 10")
print("Image Size: 224")
print("Batch Size: 16")
print("Validation Top-1 Accuracy:", val_metrics.top1)
print("Validation Top-5 Accuracy:", val_metrics.top5)
print("Test Top-1 Accuracy:", test_metrics.top1)
print("Test Top-5 Accuracy:", test_metrics.top5)
print("Training Time (minutes):", training_time / 60)
print("==========================================")
