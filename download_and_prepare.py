"""
Step 1: Download Plant Seedlings Classification dataset from Kaggle
Step 2: Convert classification dataset → YOLO classification format
Step 3: Train YOLOv8 classification model
"""

import os
import shutil
import json
import zipfile
from pathlib import Path

# ─── Kaggle credentials ─────────────────────────────────────────────────────
KAGGLE_USERNAME = "anithavakkalagadda11"
KAGGLE_KEY      = "7d3a3308469a97260d966ad938dcb985"

os.environ["KAGGLE_USERNAME"] = KAGGLE_USERNAME
os.environ["KAGGLE_KEY"]      = KAGGLE_KEY

# Write ~/.kaggle/kaggle.json so the Kaggle CLI works too
kaggle_dir = Path.home() / ".kaggle"
kaggle_dir.mkdir(exist_ok=True)
cred_file  = kaggle_dir / "kaggle.json"
cred_file.write_text(json.dumps({"username": KAGGLE_USERNAME, "key": KAGGLE_KEY}))
cred_file.chmod(0o600)

BASE_DIR    = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
YOLO_DIR    = BASE_DIR / "dataset" / "yolo_cls"

PLANT_CLASSES = [
    "Black-grass", "Charlock", "Cleavers", "Common Chickweed",
    "Common wheat", "Fat Hen", "Loose Silky-bent", "Maize",
    "Scentless Mayweed", "Shepherds Purse", "Small-flowered Cranesbill",
    "Sugar beet",
]

# Weeds vs crops label mapping (for weed detection overlay)
WEED_LABELS = {
    "Black-grass":              "WEED",
    "Charlock":                 "WEED",
    "Cleavers":                 "WEED",
    "Common Chickweed":         "WEED",
    "Common wheat":             "CROP",
    "Fat Hen":                  "WEED",
    "Loose Silky-bent":         "WEED",
    "Maize":                    "CROP",
    "Scentless Mayweed":        "WEED",
    "Shepherds Purse":          "WEED",
    "Small-flowered Cranesbill":"WEED",
    "Sugar beet":               "CROP",
}


def download_dataset():
    print("📥  Downloading Plant Seedlings dataset from Kaggle …")
    import kaggle  # noqa: F401 – triggers credential load
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    api.competition_download_files(
        "plant-seedlings-classification",
        path=str(DATASET_DIR),
        quiet=False,
    )
    print("✅  Download complete.")


def extract_dataset():
    zip_path = DATASET_DIR / "plant-seedlings-classification.zip"
    if not zip_path.exists():
        # Try any zip in the folder
        zips = list(DATASET_DIR.glob("*.zip"))
        if not zips:
            raise FileNotFoundError("No zip found in dataset/. Run download first.")
        zip_path = zips[0]

    print(f"📦  Extracting {zip_path.name} …")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(DATASET_DIR)
    print("✅  Extraction complete.")


def prepare_yolo_cls():
    """
    YOLO classification expects:
        dataset/yolo_cls/
            train/
                Black-grass/  *.png
                Charlock/     *.png
                …
            val/
                …
    We split the 'train' folder from Kaggle (which has subfolders per class)
    into 80 % train / 20 % val.
    """
    import random
    from PIL import Image as PILImage

    print("🗂️   Preparing YOLO classification dataset …")

    # Find the kaggle 'train' folder (contains class subfolders)
    src_train = DATASET_DIR / "train"
    if not src_train.exists():
        raise FileNotFoundError(
            "Expected dataset/train/ after extraction. Check zip contents."
        )

    for split in ("train", "val"):
        (YOLO_DIR / split).mkdir(parents=True, exist_ok=True)
        for cls in PLANT_CLASSES:
            (YOLO_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    random.seed(42)
    stats = {}
    for cls_folder in src_train.iterdir():
        if not cls_folder.is_dir():
            continue
        cls_name = cls_folder.name
        images   = list(cls_folder.glob("*.png")) + list(cls_folder.glob("*.jpg"))
        random.shuffle(images)
        split_idx = int(len(images) * 0.8)
        train_imgs = images[:split_idx]
        val_imgs   = images[split_idx:]

        for img_path in train_imgs:
            dest = YOLO_DIR / "train" / cls_name / img_path.name
            shutil.copy2(img_path, dest)

        for img_path in val_imgs:
            dest = YOLO_DIR / "val" / cls_name / img_path.name
            shutil.copy2(img_path, dest)

        stats[cls_name] = {"train": len(train_imgs), "val": len(val_imgs)}

    print("✅  Dataset prepared:")
    for cls, s in stats.items():
        print(f"    {cls:<35} train={s['train']:>4}  val={s['val']:>3}")

    # Save weed label mapping
    label_path = BASE_DIR / "static" / "weed_labels.json"
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text(json.dumps(WEED_LABELS, indent=2))
    print(f"💾  Weed label map saved → {label_path}")


if __name__ == "__main__":
    download_dataset()
    extract_dataset()
    prepare_yolo_cls()
    print("\n🎉  All done! Now run:  python train_model.py")
