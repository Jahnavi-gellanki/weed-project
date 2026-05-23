"""
Train YOLOv8 Classification model on Plant Seedlings dataset.

Methodology (CenterNet-inspired pipeline as per paper):
  • Backbone  : hourglass-style feature extractor (YOLOv8n backbone)
  • Task      : Classification → then combine with color-index segmentation
                for bounding-box overlay at inference time
  • Color idx : −19R + 24G − 2B ≥ 862  (from paper) for weed segmentation
"""

import os, json, shutil
from pathlib import Path
from ultralytics import YOLO

BASE_DIR    = Path(__file__).parent
YOLO_DIR    = BASE_DIR / "dataset" / "yolo_cls"
MODEL_DIR   = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# ── Augmentation config (image augmentation step in methodology) ─────────────
TRAIN_ARGS = dict(
    data      = str(YOLO_DIR),          # path to yolo_cls/
    epochs    = 50,
    imgsz     = 224,
    batch     = 32,
    lr0       = 1e-3,
    lrf       = 0.01,
    warmup_epochs = 3,
    # Augmentation (image augmentation — methodology step 1)
    hsv_h     = 0.015,
    hsv_s     = 0.7,
    hsv_v     = 0.4,
    flipud    = 0.3,
    fliplr    = 0.5,
    degrees   = 15,
    translate = 0.1,
    scale     = 0.5,
    # Output
    project   = str(MODEL_DIR),
    name      = "plant_cls",
    exist_ok  = True,
    plots     = True,
    verbose   = True,
)


def train():
    print("🚀  Starting YOLOv8n-cls training …")
    print(f"    Dataset : {YOLO_DIR}")
    print(f"    Epochs  : {TRAIN_ARGS['epochs']}")
    print(f"    ImgSize : {TRAIN_ARGS['imgsz']}")

    # Load pretrained YOLOv8 nano classification model
    model = YOLO("yolov8n-cls.pt")

    results = model.train(**TRAIN_ARGS)

    best_weight = MODEL_DIR / "plant_cls" / "weights" / "best.pt"
    final_path  = MODEL_DIR / "best_plant_model.pt"
    if best_weight.exists():
        shutil.copy2(best_weight, final_path)
        print(f"✅  Best weights copied → {final_path}")
    else:
        print("⚠️   best.pt not found, check training output.")

    # Save class names
    names_path = BASE_DIR / "static" / "class_names.json"
    class_names = [
        "Black-grass", "Charlock", "Cleavers", "Common Chickweed",
        "Common wheat", "Fat Hen", "Loose Silky-bent", "Maize",
        "Scentless Mayweed", "Shepherds Purse", "Small-flowered Cranesbill",
        "Sugar beet",
    ]
    names_path.write_text(json.dumps(class_names, indent=2))
    print(f"💾  Class names saved → {names_path}")

    print("\n📊  Training complete! Key metrics:")
    try:
        metrics = results.results_dict
        for k, v in metrics.items():
            print(f"    {k}: {v:.4f}" if isinstance(v, float) else f"    {k}: {v}")
    except Exception:
        pass

    return str(final_path)


def validate():
    """Run validation on the val split."""
    model_path = MODEL_DIR / "best_plant_model.pt"
    if not model_path.exists():
        print("❌  No trained model found. Run train() first.")
        return

    model   = YOLO(str(model_path))
    metrics = model.val(data=str(YOLO_DIR), imgsz=224, batch=32)
    print("\n📊  Validation Results:")
    print(f"    Top-1 Accuracy : {metrics.top1:.4f}")
    print(f"    Top-5 Accuracy : {metrics.top5:.4f}")


if __name__ == "__main__":
    train()
    validate()
    print("\n🎉  Done! Now run:  python app.py")
