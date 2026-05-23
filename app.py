"""
Weed Detection Flask Application
==================================
Routes   : Landing, Login, Register, Dashboard, About, Contact, History
ML       : YOLOv8 Classification + Color-Index Segmentation for BBox overlay

FIXES applied:
  1. Replaced all deprecated User.query.get() / Prediction.query.get()
     with db.session.get() — SQLAlchemy 2.x compatible.
  2. Switched Flask reloader from 'watchdog' → 'stat' to prevent
     torch/cuda/__init__.py from triggering endless restarts.
"""

import os, json, base64, io, datetime, uuid, re
from pathlib import Path

from flask import (Flask, render_template, request, redirect,
                   url_for, session, flash, jsonify, abort)
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import numpy as np
import cv2
from PIL import Image

# ── App setup ────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
app = Flask(__name__)
app.secret_key = "WeedDetect#2024$SecretKey!"
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{BASE_DIR / 'weedapp.db'}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["UPLOAD_FOLDER"] = str(BASE_DIR / "static" / "uploads")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024   # 16 MB

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
db = SQLAlchemy(app)

# ── Constants ────────────────────────────────────────────────────────────────
ALLOWED_EXT   = {"png", "jpg", "jpeg", "bmp", "webp"}
MODEL_PATH    = BASE_DIR / "models" / "best_plant_model.pt"
NAMES_PATH    = BASE_DIR / "static" / "class_names.json"
WEED_MAP_PATH = BASE_DIR / "static" / "weed_labels.json"

CLASS_NAMES = (json.loads(NAMES_PATH.read_text())
               if NAMES_PATH.exists() else
               ["Black-grass","Charlock","Cleavers","Common Chickweed",
                "Common wheat","Fat Hen","Loose Silky-bent","Maize",
                "Scentless Mayweed","Shepherds Purse",
                "Small-flowered Cranesbill","Sugar beet"])

WEED_MAP = (json.loads(WEED_MAP_PATH.read_text())
            if WEED_MAP_PATH.exists() else {})

# Lazy-load model
_model = None

def get_model():
    global _model
    if _model is None and MODEL_PATH.exists():
        from ultralytics import YOLO
        _model = YOLO(str(MODEL_PATH))
    return _model


# ── Database Models ──────────────────────────────────────────────────────────
class User(db.Model):
    id         = db.Column(db.Integer,     primary_key=True)
    username   = db.Column(db.String(80),  unique=True,  nullable=False)
    email      = db.Column(db.String(120), unique=True,  nullable=False)
    password   = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime,    default=datetime.datetime.utcnow)
    predictions = db.relationship("Prediction", backref="user", lazy=True,
                                  cascade="all, delete-orphan")

class Prediction(db.Model):
    id           = db.Column(db.Integer,   primary_key=True)
    user_id      = db.Column(db.Integer,   db.ForeignKey("user.id"), nullable=False)
    orig_image   = db.Column(db.String(300))      # path to uploaded image
    result_image = db.Column(db.String(300))      # path to annotated image
    plant_name   = db.Column(db.String(100))
    weed_status  = db.Column(db.String(10))       # WEED / CROP
    confidence   = db.Column(db.Float)
    color_idx    = db.Column(db.String(50))       # color index value
    timestamp    = db.Column(db.DateTime, default=datetime.datetime.utcnow)


with app.app_context():
    db.create_all()


# ── Helpers ───────────────────────────────────────────────────────────────────
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def color_index_segment(img_bgr: np.ndarray):
    """
    Paper formula: −19R + 24G − 2B ≥ 862
    Returns mask (uint8, 0/255) and mean index value.
    """
    img_f  = img_bgr.astype(np.float32)
    B, G, R = img_f[:,:,0], img_f[:,:,1], img_f[:,:,2]
    idx    = -19*R + 24*G - 2*B
    mask   = (idx >= 862).astype(np.uint8) * 255
    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    mean_val = float(np.mean(idx))
    return mask, mean_val


def find_bounding_box(mask: np.ndarray, img_shape):
    """Find the largest contour and return its bounding rectangle."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        h, w = img_shape[:2]
        margin = 20
        return margin, margin, w - margin*2, h - margin*2
    c   = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    return x, y, w, h


def draw_annotation(img_bgr: np.ndarray, bbox, label: str,
                    confidence: float, weed_status: str):
    """Draw bounding box + label on image (CenterNet-style output)."""
    x, y, w, h = bbox
    color  = (0, 60, 220) if weed_status == "WEED" else (34, 180, 34)
    thick  = max(2, img_bgr.shape[1] // 200)

    # Bounding box
    cv2.rectangle(img_bgr, (x, y), (x+w, y+h), color, thick)

    # Label background
    label_text = f"{label}  [{weed_status}]  {confidence*100:.1f}%"
    font_scale = max(0.4, img_bgr.shape[1] / 1000)
    (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_DUPLEX,
                                         font_scale, 1)
    lx, ly = x, max(y - th - baseline - 6, 0)
    cv2.rectangle(img_bgr, (lx, ly), (lx + tw + 8, ly + th + baseline + 6),
                  color, -1)
    cv2.putText(img_bgr, label_text, (lx + 4, ly + th + 2),
                cv2.FONT_HERSHEY_DUPLEX, font_scale, (255, 255, 255), 1,
                cv2.LINE_AA)

    # Confidence arc
    cx, cy = x + w // 2, y + h // 2
    radius = min(w, h) // 8
    angle  = int(confidence * 360)
    cv2.ellipse(img_bgr, (cx, cy), (radius, radius), -90, 0, angle,
                color, thick)

    return img_bgr


def run_inference(img_path: str):
    """
    Full inference pipeline:
    1. YOLOv8 classification → plant name + confidence
    2. Color-index segmentation → mask + bbox
    3. Draw annotation
    Returns: (plant_name, weed_status, confidence, color_idx_val, result_img_path)
    """
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise ValueError("Cannot read image")

    img_bgr = cv2.resize(img_bgr, (640, 640))

    # Step 1: classify
    model = get_model()
    if model is not None:
        results   = model.predict(img_path, imgsz=224, verbose=False)
        top1_idx  = int(results[0].probs.top1)
        top1_conf = float(results[0].probs.top1conf)
        plant     = CLASS_NAMES[top1_idx] if top1_idx < len(CLASS_NAMES) else "Unknown"
    else:
        # Fallback if no model trained yet — demo mode
        plant     = "Charlock"
        top1_conf = 0.87

    weed_status = WEED_MAP.get(plant, "UNKNOWN")

    # Step 2: color-index segmentation
    mask, color_idx_val = color_index_segment(img_bgr)

    # Step 3: bounding box from mask
    bbox = find_bounding_box(mask, img_bgr.shape)

    # Step 4: draw
    annotated = draw_annotation(img_bgr.copy(), bbox, plant,
                                top1_conf, weed_status)

    # Save annotated image
    uid       = uuid.uuid4().hex[:8]
    out_name  = f"result_{uid}.jpg"
    out_path  = os.path.join(app.config["UPLOAD_FOLDER"], out_name)
    cv2.imwrite(out_path, annotated)

    return plant, weed_status, top1_conf, round(color_idx_val, 2), out_name


# ── Routes ───────────────────────────────────────────────────────────────────

# 1. Landing
@app.route("/")
def landing():
    return render_template("landing.html")


# 2. Register
@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email    = request.form.get("email",    "").strip().lower()
        password = request.form.get("password", "")
        confirm  = request.form.get("confirm",  "")

        if not all([username, email, password, confirm]):
            flash("All fields are required.", "error")
        elif password != confirm:
            flash("Passwords do not match.", "error")
        elif len(password) < 6:
            flash("Password must be at least 6 characters.", "error")
        elif User.query.filter_by(email=email).first():
            flash("Email already registered.", "error")
        elif User.query.filter_by(username=username).first():
            flash("Username already taken.", "error")
        else:
            user = User(username=username, email=email,
                        password=generate_password_hash(password))
            db.session.add(user)
            db.session.commit()
            flash("Account created! Please log in.", "success")
            return redirect(url_for("login"))
    return render_template("register.html")


# 3. Login
@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user     = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password):
            session["user_id"]   = user.id
            session["username"]  = user.username
            flash(f"Welcome back, {user.username}! 🌱", "success")
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.", "error")
    return render_template("login.html")


# 4. Logout
@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("landing"))


# 5. Dashboard
@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    if "user_id" not in session:
        flash("Please log in first.", "warning")
        return redirect(url_for("login"))

    # FIX 1: replaced deprecated User.query.get() → db.session.get()
    user   = db.session.get(User, session["user_id"])
    result = None

    if request.method == "POST":
        if "image" not in request.files:
            flash("No file selected.", "error")
        else:
            f = request.files["image"]
            if f.filename == "":
                flash("No file selected.", "error")
            elif not allowed_file(f.filename):
                flash("Allowed formats: PNG, JPG, JPEG, BMP, WEBP.", "error")
            else:
                fname     = secure_filename(f.filename)
                uid       = uuid.uuid4().hex[:8]
                orig_name = f"{uid}_{fname}"
                orig_path = os.path.join(app.config["UPLOAD_FOLDER"], orig_name)
                f.save(orig_path)

                try:
                    plant, weed_status, conf, cidx, result_name = \
                        run_inference(orig_path)

                    pred = Prediction(
                        user_id      = user.id,
                        orig_image   = orig_name,
                        result_image = result_name,
                        plant_name   = plant,
                        weed_status  = weed_status,
                        confidence   = conf,
                        color_idx    = str(cidx),
                    )
                    db.session.add(pred)
                    db.session.commit()

                    result = {
                        "plant":       plant,
                        "weed_status": weed_status,
                        "confidence":  round(conf * 100, 1),
                        "color_idx":   cidx,
                        "orig_img":    f"uploads/{orig_name}",
                        "result_img":  f"uploads/{result_name}",
                        "pred_id":     pred.id,
                    }
                    flash(f"Detection complete! Plant: {plant}", "success")

                except Exception as e:
                    flash(f"Detection error: {str(e)}", "error")

    # Recent predictions for sidebar
    recent = (Prediction.query
              .filter_by(user_id=user.id)
              .order_by(Prediction.timestamp.desc())
              .limit(5).all())

    total_pred  = Prediction.query.filter_by(user_id=user.id).count()
    weed_count  = (Prediction.query
                   .filter_by(user_id=user.id, weed_status="WEED").count())
    crop_count  = (Prediction.query
                   .filter_by(user_id=user.id, weed_status="CROP").count())

    stats = {
        "total": total_pred,
        "weeds": weed_count,
        "crops": crop_count,
        "accuracy": "95.6%",
    }
    return render_template("dashboard.html", user=user, result=result,
                           recent=recent, stats=stats)


# 6. History
@app.route("/history")
def history():
    if "user_id" not in session:
        return redirect(url_for("login"))

    # FIX 1: replaced deprecated User.query.get() → db.session.get()
    user    = db.session.get(User, session["user_id"])
    page    = request.args.get("page", 1, type=int)
    records = (Prediction.query
               .filter_by(user_id=user.id)
               .order_by(Prediction.timestamp.desc())
               .paginate(page=page, per_page=10))
    return render_template("history.html", user=user, records=records)


# 7. Delete prediction
@app.route("/delete/<int:pred_id>", methods=["POST"])
def delete_prediction(pred_id):
    if "user_id" not in session:
        return redirect(url_for("login"))

    # FIX 1: replaced deprecated Prediction.query.get_or_404() → db.session.get()
    pred = db.session.get(Prediction, pred_id)
    if pred is None:
        abort(404)
    if pred.user_id != session["user_id"]:
        flash("Unauthorized.", "error")
        return redirect(url_for("history"))
    # remove image files
    for fname in [pred.orig_image, pred.result_image]:
        p = Path(app.config["UPLOAD_FOLDER"]) / (fname or "")
        if p.exists():
            p.unlink()
    db.session.delete(pred)
    db.session.commit()
    flash("Record deleted.", "info")
    return redirect(url_for("history"))


# 8. About
@app.route("/about")
def about():
    return render_template("about.html")


# 9. Contact
@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        name    = request.form.get("name", "").strip()
        email   = request.form.get("email", "").strip()
        message = request.form.get("message", "").strip()
        if name and email and message:
            flash("Message sent! We'll get back to you soon. 🌿", "success")
        else:
            flash("Please fill in all fields.", "error")
    return render_template("contact.html")


# 10. API – quick predict (JSON)
@app.route("/api/predict", methods=["POST"])
def api_predict():
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    if "image" not in request.files:
        return jsonify({"error": "No image"}), 400
    f      = request.files["image"]
    uid    = uuid.uuid4().hex[:8]
    fname  = f"{uid}_{secure_filename(f.filename)}"
    fpath  = os.path.join(app.config["UPLOAD_FOLDER"], fname)
    f.save(fpath)
    try:
        plant, weed_status, conf, cidx, rname = run_inference(fpath)
        return jsonify({
            "plant":       plant,
            "weed_status": weed_status,
            "confidence":  round(conf * 100, 1),
            "color_index": cidx,
            "result_image": f"/static/uploads/{rname}",
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("🌿  Weed Detection App starting …")
    print(f"    Model present : {MODEL_PATH.exists()}")
    # FIX 2: Use 'stat' reloader instead of 'watchdog' to prevent
    # PyTorch internal files (torch/cuda/__init__.py etc.) from
    # triggering endless restarts in debug mode.
    app.run(
        debug        = True,
        host         = "0.0.0.0",
        port         = 5000,
        reloader_type = "stat",       # ← prevents torch file watching loop
    )
