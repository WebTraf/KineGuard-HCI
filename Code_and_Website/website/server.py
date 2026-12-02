"""
KineGuard web application (final submission)
============================================
Author: Nitai Dasa Agrawal (24MCCE02)

Runs the final KineGuard model from the term paper (models/kinefusion_bundle.joblib):
32 raw Kinect signals -> 42 rotation-free 3D speeds -> 207 multi-scale features
(100 / 233 / 500 ms causal windows) -> 4-model soft-voting ensemble -> confidence
safety gate (tau, default 0.55, applied in the browser so it can be changed live).
The published single-layer MLP baseline (Madeo et al., 2013) runs alongside for comparison.
"""

from __future__ import annotations

import functools
import io
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from flask import (
    Flask,
    abort,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

WEB_DIR = Path(__file__).resolve().parent
ROOT_DIR = WEB_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.feature_engineering import (  # noqa: E402
    PHASE_CODE_TO_NAME,
    PHASE_INDEX_TO_CODE,
    extract_multiscale_temporal_kinematic_features,
)

app = Flask(__name__)
app.secret_key = os.environ.get("KINEGUARD_SECRET", "kineguard-final-24mcce02")
DB_PATH = Path(os.environ.get("KINEGUARD_DB", WEB_DIR / "users.db"))

FINAL_PATH = ROOT_DIR / "models" / "kinefusion_bundle.joblib"
METRICS_PATH = ROOT_DIR / "results" / "benchmark_metrics.json"
FIGURES_DIR = ROOT_DIR / "figures"
PAPER_DIR = ROOT_DIR / "paper"
PAPER_PDF = "Term_Paper_Final_24MCCE02_Nitai_Dasa_Agrawal.pdf"
SAMPLES_DIR = ROOT_DIR / "sample_sessions"
MRI_ATLAS = WEB_DIR / "static" / "img" / "mri" / "atlas.json"
DEFAULT_TAU = 0.55
WINDOWS = (3, 7, 15)  # 100 ms, 233 ms, 500 ms at 30 Hz

# built-in sessions offered in the workspace drop-down
SESSIONS = {
    "class_demo": ("Class demo · MRI navigation (15 s)", ROOT_DIR / "class_demo" / "kineguard_class_demo.csv"),
    "surgical_mri": ("Surgical MRI session (8 s)", ROOT_DIR / "data" / "demo_surgical_mri_session.csv"),
    "midas_touch": ("Midas Touch stress test (8 s)", ROOT_DIR / "data" / "demo_midas_touch_challenge.csv"),
}

# Numbers quoted in the term paper (headline figures shown on the site)
PAPER = {
    "baseline_acc": 56.10, "stage1_acc": 70.23, "final_acc": 92.00,
    "baseline_f1": 49.78, "final_f1": 91.00,
    "baseline_auc": 81.17, "final_auc": 99.18,
    "baseline_fcr": 16.17, "stage1_fcr": 17.55, "final_fcr": 3.03, "gated_fcr": 0.94,
    "gated_recall": 87.8, "gated_precision": 97.6, "reduction": 94.2,
    "latency_ms": 0.079, "tau": DEFAULT_TAU,
}


@functools.lru_cache(maxsize=1)
def load_final():
    return joblib.load(FINAL_PATH)


def load_baseline():
    """The published single-layer MLP baseline, trained alongside the final model."""
    b = load_final()
    return {"baseline_mlp": b["baseline_mlp"], "scaler_raw": b["scaler_raw"]}


@functools.lru_cache(maxsize=1)
def load_metrics() -> Dict[str, Any]:
    with open(METRICS_PATH) as fh:
        return json.load(fh)


# ----------------------------------------------------------------------------- users
def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_exc: Any) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL
        )
        """
    )
    if conn.execute("SELECT id FROM users WHERE email = ?", ("nitai@kineguard.app",)).fetchone() is None:
        conn.execute(
            "INSERT INTO users (full_name, email, password_hash) VALUES (?, ?, ?)",
            ("Nitai Dasa Agrawal (24MCCE02)", "nitai@kineguard.app", generate_password_hash("SurgeonDemo2026!")),
        )
    conn.commit()
    conn.close()


@app.before_request
def load_user() -> None:
    uid, email = session.get("user_id"), session.get("user_email")
    g.user = None
    if uid and email:
        # the email check keeps an old cookie from matching a different account
        # if the user database is recreated (e.g. on serverless hosting)
        g.user = get_db().execute("SELECT * FROM users WHERE id = ? AND email = ?", (uid, email)).fetchone()


def login_required(view):
    @functools.wraps(view)
    def wrapped(**kwargs):
        if g.user is None:
            return redirect(url_for("login"))
        return view(**kwargs)

    return wrapped


def sign_in(user) -> None:
    session.clear()
    session["user_id"] = user["id"]
    session["user_email"] = user["email"]


# ----------------------------------------------------------------------------- inference
def predict(X_raw: np.ndarray):
    """Return (final_probs, baseline_probs, X_feat) for raw 32-column frames."""
    b = load_final()
    X_feat, _, _ = extract_multiscale_temporal_kinematic_features(X_raw, windows=WINDOWS)
    fp = b["final_agent"].predict_proba(b["scaler_full"].transform(X_feat))
    base = load_baseline()
    bp = base["baseline_mlp"].predict_proba(base["scaler_raw"].transform(X_raw))
    return fp, bp, X_feat


def run_inference(df: pd.DataFrame) -> Dict[str, Any]:
    has_gt = "Phase" in df.columns
    y_true = df["Phase"].astype(str).str.strip().tolist() if has_gt else None
    X_df = df.drop(columns=["Phase"]) if has_gt else df
    if X_df.shape[1] < 32 or len(X_df) < 10:
        raise ValueError("expected at least 10 rows and 32 motion columns (X1-X32)")
    X_raw = X_df.iloc[:, :32].to_numpy(dtype=np.float64)

    fp, bp, X_feat = predict(X_raw)
    s_idx = PHASE_INDEX_TO_CODE.index("S")
    rh_speed = X_feat[:, 33]

    frames: List[Dict[str, Any]] = []
    for idx in range(len(X_raw)):
        frames.append(
            {
                "frame": idx,
                "time_s": round(idx / 30.0, 2),
                "ground_truth": y_true[idx] if y_true is not None else None,
                "baseline_phase": PHASE_INDEX_TO_CODE[int(np.argmax(bp[idx]))],
                "baseline_s": round(float(bp[idx, s_idx]), 4),
                "int_phase": PHASE_INDEX_TO_CODE[int(np.argmax(fp[idx]))],
                "int_probs": {code: round(float(fp[idx, i]), 4) for i, code in enumerate(PHASE_INDEX_TO_CODE)},
                "rh_speed": round(float(rh_speed[idx]), 5),
                # recorded hand velocities (X1-X3 left hand, X4-X6 right hand)
                "lh": [round(float(v), 5) for v in X_raw[idx, 0:3]],
                "rh": [round(float(v), 5) for v in X_raw[idx, 3:6]],
            }
        )

    return {
        "n_frames": len(frames),
        "stage_label": "Final model · 207 features",
        "has_ground_truth": has_gt,
        "phases": PHASE_CODE_TO_NAME,
        "frames": frames,
    }


@functools.lru_cache(maxsize=1)
def stroke_template() -> np.ndarray:
    """20 consecutive frames ending in the middle of a recorded Stroke (used by the What-if panel)."""
    df = pd.read_csv(SESSIONS["surgical_mri"][1])
    y = df["Phase"].to_numpy()
    X = df.drop(columns=["Phase"]).to_numpy(dtype=np.float64)[:, :32]
    s = np.where(y == "S")[0]
    end = int(s[len(s) // 2]) + 1
    seq = X[max(0, end - 20):end]
    if len(seq) < 20:
        seq = np.vstack([np.repeat(seq[:1], 20 - len(seq), axis=0), seq])
    return seq


# ----------------------------------------------------------------------------- pages
@app.route("/")
def landing():
    return render_template("landing.html", P=PAPER)


@app.route("/results")
def results():
    return render_template("results.html", P=PAPER, paper_pdf=PAPER_PDF)


@app.route("/favicon.ico")
def favicon():
    return redirect(url_for("static", filename="img/logo.svg"), code=301)


@app.route("/login", methods=("GET", "POST"))
def login():
    if g.user is not None:
        return redirect(url_for("studio"))
    if request.method == "POST":
        if request.form.get("demo_login") == "1":
            sign_in(get_db().execute("SELECT * FROM users WHERE email = ?", ("nitai@kineguard.app",)).fetchone())
            return redirect(url_for("studio"))
        email = request.form.get("email", "").strip().lower()
        pw = request.form.get("password", "")
        user = get_db().execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        if user is None or not check_password_hash(user["password_hash"], pw):
            flash("Incorrect email or password.", "danger")
        else:
            sign_in(user)
            return redirect(url_for("studio"))
    return render_template("login.html")


@app.route("/register", methods=("GET", "POST"))
def register():
    if g.user is not None:
        return redirect(url_for("studio"))
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        pw = request.form.get("password", "")
        if not full_name or "@" not in email or len(pw) < 6:
            flash("Please provide your name, a valid email, and a password (6+ characters).", "danger")
        else:
            db = get_db()
            try:
                db.execute(
                    "INSERT INTO users (full_name, email, password_hash) VALUES (?, ?, ?)",
                    (full_name, email, generate_password_hash(pw)),
                )
                db.commit()
                flash("Account created. Please log in.", "success")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("An account with this email already exists.", "danger")
    return render_template("register.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("landing"))


@app.route("/studio")
@login_required
def studio():
    samples = sorted(p.name for p in SAMPLES_DIR.glob("*.csv")) if SAMPLES_DIR.exists() else []
    sessions = [(k, v[0]) for k, v in SESSIONS.items() if v[1].exists()]
    with open(MRI_ATLAS) as fh:
        mri_slices = json.load(fh)["slices"]
    return render_template("studio.html", samples=samples, sessions=sessions, tau=DEFAULT_TAU, mri_slices=mri_slices)


# ----------------------------------------------------------------------------- files
@app.route("/figures/<path:name>")
def figure(name):
    if not name.endswith(".png"):
        abort(404)
    return send_from_directory(FIGURES_DIR, name)


@app.route("/paper")
def paper():
    return send_from_directory(PAPER_DIR, PAPER_PDF)


@app.route("/samples/<path:name>")
@login_required
def sample_file(name):
    if not name.endswith(".csv"):
        abort(404)
    return send_from_directory(SAMPLES_DIR, name, as_attachment=True)


@app.route("/sessions/<key>.csv")
@login_required
def session_file(key):
    if key not in SESSIONS:
        abort(404)
    p = SESSIONS[key][1]
    return send_from_directory(p.parent, p.name, as_attachment=True)


# ----------------------------------------------------------------------------- APIs
@app.route("/api/session/<key>")
@login_required
def api_session(key):
    if key not in SESSIONS:
        return jsonify({"error": "Unknown session"}), 404
    return jsonify(run_inference(pd.read_csv(SESSIONS[key][1])))


@app.route("/api/infer_csv", methods=["POST"])
@login_required
def api_infer_csv():
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file uploaded"}), 400
    try:
        df = pd.read_csv(io.StringIO(f.read().decode("utf-8")))
        return jsonify(run_inference(df))
    except Exception:
        return jsonify({"error": "Could not read that file. Upload a CSV with 32 motion columns (X1-X32)."}), 400


@app.route("/api/whatif", methods=["POST"])
@login_required
def api_whatif():
    """Scale a recorded 20-frame Stroke and classify its last frame.

    speed  - how fast the hand moves in the final 5 frames (x recorded)
    history - how much the hand moved in the 15 frames before (x recorded)
    burst  - strength of the acceleration burst in the final 3 frames (x recorded)
    """
    p = request.get_json(silent=True) or {}
    clip = lambda v, d: float(np.clip(float(p.get(v, d)), 0.0, 3.0))  # noqa: E731
    speed, history, burst = clip("speed", 1.0), clip("history", 1.0), clip("burst", 1.0)

    seq = stroke_template().copy()
    vel = list(range(0, 12)) + list(range(24, 28))      # velocity columns + scalar speeds
    accel = list(range(12, 24)) + list(range(28, 32))   # acceleration columns + scalar accelerations
    seq[:15, vel] *= history
    seq[:15, accel] *= history
    seq[15:, vel] *= speed
    seq[17:, accel] *= burst

    fp, bp, _ = predict(seq)
    return jsonify(
        {
            "probs": {code: round(float(fp[-1, i]), 4) for i, code in enumerate(PHASE_INDEX_TO_CODE)},
            "baseline_phase": PHASE_INDEX_TO_CODE[int(np.argmax(bp[-1]))],
        }
    )


@app.route("/api/metrics")
def api_metrics():
    m = load_metrics()
    models = m["models"]
    final = models["Proposed NeuroTree-KineFusion Multimodal Agent (Final)"]
    base = models["Published MLP Neural Network Baseline (Madeo et al., 2013)"]
    short = {
        "Multinomial Logistic Regression (Linear Baseline)": "Logistic regression",
        "Shallow Random Forest (Depth-8 Baseline)": "Shallow random forest",
        "Published MLP Neural Network Baseline (Madeo et al., 2013)": "Published MLP baseline",
        "Histogram Gradient Boosting (Raw Telemetry)": "Gradient boosting",
        "Week-3 Milestone: Spatial Bimanual-Coupled Ensemble": "Stage 1 · 3D hand speeds",
        "Proposed NeuroTree-KineFusion Multimodal Agent (Final)": "KineGuard final",
    }
    return jsonify(
        {
            "models": [
                {
                    "name": short.get(k, k),
                    "features": v["feature_description"],
                    "accuracy": v["accuracy_pct"],
                    "macro_f1": v["macro_f1_pct"],
                    "roc_auc": v["roc_auc_pct"],
                    "fcr": v["midas_touch"]["default_midas_false_command_rate_pct"],
                }
                for k, v in models.items()
            ],
            "classes": PHASE_INDEX_TO_CODE,
            "final_cm": final["confusion_matrix_norm_pct"],
            "baseline_cm": base["confusion_matrix_norm_pct"],
            "final_f1": {c: final["per_class"][c]["f1_pct"] for c in PHASE_INDEX_TO_CODE},
            "baseline_f1": {c: base["per_class"][c]["f1_pct"] for c in PHASE_INDEX_TO_CODE},
            "tau_sweep": final["midas_touch"]["threshold_sweep"],
            "groups": m["group_importance_summary"],
            "episode": m.get("contiguous_episode_protocol"),
        }
    )


init_db()
load_final()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    app.run(host="0.0.0.0", port=port, debug=False)
