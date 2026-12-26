from ultralytics import YOLO

# Load your trained model
model = YOLO(r"D:\Gallstone_YOLO11_Project\results\baseline-3\weights\best.pt")

# Predict on one image
results = model.predict(
    source=r"D:\Gallstone_YOLO11_Project\dataset_safe\test\Adenomyomatosis\g17 (21).jpg",
    imgsz=224,
    save=True
)

# Display prediction results
for r in results:

    print("=" * 50)

    # Predicted class
    print("Predicted Disease :", r.names[r.probs.top1])

    # Confidence of predicted class
    print("Confidence        :", f"{float(r.probs.top1conf)*100:.2f}%")

    print("\nClass Probabilities")
    print("-" * 50)

    # Print probability of every class
    for i, p in enumerate(r.probs.data):
        print(f"{r.names[i]:25s} : {float(p)*100:.2f}%")

    print("=" * 50)