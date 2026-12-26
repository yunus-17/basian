from PIL import Image
import os

DATASET = r"D:\Gallstone_YOLO11_Project\dataset_safe"

total = 0
valid = 0
bad = 0
sizes = {}

for root, dirs, files in os.walk(DATASET):
    for file in files:
        if not file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        total += 1
        path = os.path.join(root, file)

        try:
            with Image.open(path) as img:
                img.verify()

            with Image.open(path) as img:
                size = img.size

            sizes[size] = sizes.get(size, 0) + 1
            valid += 1

        except Exception as e:
            bad += 1
            print("BAD IMAGE:", path)
            print("ERROR:", e)

print("\n==============================")
print("IMAGE DATASET CHECK")
print("==============================")
print("Total images :", total)
print("Valid images :", valid)
print("Bad images   :", bad)

print("\nMost common image sizes:")

for size, count in sorted(sizes.items(), key=lambda x: x[1], reverse=True)[:15]:
    print(f"{size}: {count}")

print("==============================")