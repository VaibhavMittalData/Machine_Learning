import zipfile
import os
import shutil

# filenames
INPUT_ZIP = "pytorch/data.zip"
EXTRACT_DIR = "extracted"
OUTPUT_DIR = "yolo_dataset"
OUTPUT_ZIP = "yolo_dataset.zip"

# clean old folders
for folder in [EXTRACT_DIR, OUTPUT_DIR]:
    if os.path.exists(folder):
        shutil.rmtree(folder)

# unzip input file
with zipfile.ZipFile(INPUT_ZIP, "r") as z:
    z.extractall(EXTRACT_DIR)

# create YOLO folders
paths = [
    f"{OUTPUT_DIR}/images/train",
    f"{OUTPUT_DIR}/images/val",
    f"{OUTPUT_DIR}/labels/train",
    f"{OUTPUT_DIR}/labels/val",
]

for p in paths:
    os.makedirs(p, exist_ok=True)

# move images & create empty label files
def process(split):
    for cls in ["Accident", "Non Accident"]:
        src = f"{EXTRACT_DIR}/data/{split}/{cls}"
        if not os.path.exists(src):
            continue

        for file in os.listdir(src):
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                shutil.copy(
                    os.path.join(src, file),
                    f"{OUTPUT_DIR}/images/{split}/{file}"
                )
                label_path = f"{OUTPUT_DIR}/labels/{split}/{os.path.splitext(file)[0]}.txt"
                open(label_path, "w").close()

process("train")
process("val")

# zip final YOLO dataset
with zipfile.ZipFile(OUTPUT_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(OUTPUT_DIR):
        for f in files:
            full_path = os.path.join(root, f)
            z.write(full_path, arcname=full_path.replace(OUTPUT_DIR + os.sep, ""))

print("✅ DONE: yolo_dataset.zip created successfully")
