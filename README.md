# 🌿 WeedDetect AI — Full Setup Guide

## Project Structure
```
weed_detection/
├── app.py                    # Flask main application
├── download_and_prepare.py   # Download & prepare Kaggle dataset
├── train_model.py            # Train YOLOv8 model
├── requirements.txt
├── static/
│   ├── css/style.css         # Dynamic multi-color stylesheet
│   ├── js/main.js            # Interactive JS
│   └── uploads/              # User-uploaded & result images
├── templates/
│   ├── base.html             # Layout with navbar + footer
│   ├── landing.html          # Home / Landing page
│   ├── login.html            # Login page
│   ├── register.html         # Register page
│   ├── dashboard.html        # User dashboard + detection
│   ├── history.html          # Detection history
│   ├── about.html            # About / methodology
│   └── contact.html          # Contact form
└── models/
    └── best_plant_model.pt   # (generated after training)
```

---

## Quick Start (3 Steps)

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Download dataset + train model
```bash
python download_and_prepare.py    # Downloads from Kaggle & prepares YOLO format
python train_model.py             # Trains YOLOv8n-cls for 50 epochs (~20-40 min on GPU)
```

### Step 3 — Run the Flask app
```bash
python app.py
```
Then open: http://localhost:5000

---

## Demo Mode (No Training Required)
The app works even WITHOUT a trained model — it uses color-index segmentation
to draw a bounding box and shows "Charlock" as a placeholder classification.
To get real predictions, complete Step 2 first.

---

## Kaggle Credentials
Already configured in `download_and_prepare.py`:
- Username: `anithavakkalagadda11`
- Key: `7d3a3308469a97260d966ad938dcb985`

---

## Model Architecture
| Component          | Details                        |
|--------------------|-------------------------------|
| Model              | YOLOv8n-cls (CenterNet-style) |
| Backbone           | Hourglass-style Feature Net   |
| Training Split     | 80% train / 20% val           |
| Input Size         | 224 × 224 px                  |
| Classes            | 12 plant species               |
| Augmentation       | Flip, rotate, scale, HSV      |
| Epochs             | 50                            |

## Detection Pipeline
1. **Image Acquisition** — User uploads field image
2. **YOLOv8 Classification** — Identifies plant species + confidence
3. **Color-Index Segmentation** — Applies `−19R + 24G − 2B ≥ 862` formula
4. **Bounding Box** — Largest contour from segmentation mask
5. **Annotation** — Species name + WEED/CROP + confidence% drawn on image
6. **Storage** — Result saved to DB with history tracking

## Plant Classes (12)
| Species                    | Label |
|----------------------------|-------|
| Black-grass                | WEED  |
| Charlock                   | WEED  |
| Cleavers                   | WEED  |
| Common Chickweed           | WEED  |
| Common wheat               | CROP  |
| Fat Hen                    | WEED  |
| Loose Silky-bent           | WEED  |
| Maize                      | CROP  |
| Scentless Mayweed          | WEED  |
| Shepherds Purse            | WEED  |
| Small-flowered Cranesbill  | WEED  |
| Sugar beet                 | CROP  |

## Field Test Results (from paper)
- **Precision**: 95.6%
- **Recall**: 95.0%
- **F1 Score**: 0.953
- **Color Index**: −19R + 24G − 2B ≥ 862

## Pages
| URL         | Page         |
|-------------|--------------|
| /           | Landing      |
| /login      | Login        |
| /register   | Register     |
| /dashboard  | Dashboard    |
| /history    | History      |
| /about      | About        |
| /contact    | Contact      |
| /logout     | Logout       |
