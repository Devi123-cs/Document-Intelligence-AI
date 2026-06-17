import os
import random
import shutil

SOURCE = "data/rvl-cdip/test"
TRAIN = "data/rvl-cdip/train"

classes = ["email", "invoice", "memo", "resume"]

for cls in classes:

    source_folder = os.path.join(SOURCE, cls)
    train_folder = os.path.join(TRAIN, cls)

    os.makedirs(train_folder, exist_ok=True)

    files = [
        f for f in os.listdir(source_folder)
        if f.endswith(".tif")
    ]

    random.shuffle(files)

    train_files = files[:200]

    for file in train_files:

        shutil.copy(
            os.path.join(source_folder, file),
            os.path.join(train_folder, file)
        )

print("Train dataset created successfully!")