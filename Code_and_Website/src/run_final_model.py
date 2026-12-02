"""
Run the final KineGuard model on the held-out test frames and print its results.

Nothing here is copied from the paper: every number is computed now, from the model's own
predictions on frames it never saw during training. Nothing is written to disk.

  1. Loads the saved final model and the published MLP baseline (models/kinefusion_bundle.joblib).
  2. Loads the UCI Gesture Phase Segmentation dataset (data/gesture_phase_uci_4538.csv).
  3. Recreates the 80/20 split (seed 42) and checks it matches the split saved with the model.
  4. Builds the 207 features (100 / 233 / 500 ms causal windows) and runs both models on the
     1,975 held-out frames, batch by batch, with a running score.
  5. Prints accuracy, Macro-F1, ROC-AUC, false-click rate (with and without the safety gate),
     per-phase F1, the confusion matrix and the time per frame.

Run from the project folder:
    python3 src/run_final_model.py              # default safety gate tau = 0.55
    python3 src/run_final_model.py --tau 0.7    # try another gate
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.feature_engineering import extract_multiscale_temporal_kinematic_features  # noqa: E402

warnings.filterwarnings("ignore")
NAMES = {"D": "Rest", "P": "Preparation", "S": "Stroke", "H": "Hold", "R": "Retraction"}
TTY = sys.stdout.isatty()
C = {k: (v if TTY else "") for k, v in
     {"b": "\033[1m", "g": "\033[32m", "c": "\033[36m", "y": "\033[33m", "r": "\033[31m", "d": "\033[2m", "x": "\033[0m"}.items()}


def false_click_rate(y_true, clicks, s):
    non_stroke = y_true != s
    return (clicks & non_stroke).sum() / non_stroke.sum() * 100


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tau", type=float, default=0.55, help="safety-gate confidence threshold (default 0.55)")
    ap.add_argument("--batch", type=int, default=125, help="frames per progress step (default 125)")
    args = ap.parse_args()

    print(f"{C['b']}{'=' * 74}\n  KineGuard - final model on held-out test frames\n{'=' * 74}{C['x']}")

    t0 = time.perf_counter()
    bundle = joblib.load(ROOT / "models" / "kinefusion_bundle.joblib")
    model, scaler_full = bundle["final_agent"], bundle["scaler_full"]
    baseline, scaler_raw = bundle["baseline_mlp"], bundle["scaler_raw"]
    classes = list(bundle["class_codes"])
    s = classes.index("S")
    print(f"[1/5] Loaded final model ({len(model.estimators_)}-model ensemble: "
          f"{', '.join(n for n, _ in model.estimators)}) and baseline MLP  ({time.perf_counter() - t0:.1f} s)")

    df = pd.read_csv(ROOT / "data" / "gesture_phase_uci_4538.csv")
    X_raw = df.drop(columns=["Phase"]).to_numpy(dtype=np.float64)
    y = np.array([classes.index(p) for p in df["Phase"].astype(str)])
    print(f"[2/5] Dataset: {len(df):,} frames at 30 Hz, {X_raw.shape[1]} motion signals per frame")

    _, te_idx = train_test_split(np.arange(len(y)), test_size=0.20, random_state=42, stratify=y)
    same = np.array_equal(np.sort(te_idx), np.sort(bundle["te_idx"]))
    print(f"[3/5] Held-out test frames: {len(te_idx):,}  "
          f"(split matches the one saved with the model: {C['g'] + 'yes' if same else C['r'] + 'NO'}{C['x']})")
    if not same:
        sys.exit("The test split does not match the trained model; results would not be held-out.")

    t = time.perf_counter()
    X_full, _, _ = extract_multiscale_temporal_kinematic_features(X_raw, windows=(3, 7, 15))
    print(f"[4/5] Built {X_full.shape[1]} features per frame (100 / 233 / 500 ms windows)  "
          f"({time.perf_counter() - t:.1f} s)")

    print(f"[5/5] Classifying the {len(te_idx):,} test frames:\n")
    print(f"      {'frames':>11}   {'KineGuard acc':>13}   {'baseline acc':>12}   {'ms / frame':>10}")
    y_te = y[te_idx]
    probs, base_pred, infer_s = [], [], 0.0
    for i in range(0, len(te_idx), args.batch):
        idx = te_idx[i:i + args.batch]
        t = time.perf_counter()
        probs.append(model.predict_proba(scaler_full.transform(X_full[idx])))
        infer_s += time.perf_counter() - t
        base_pred.append(baseline.predict(scaler_raw.transform(X_raw[idx])))
        n = i + len(idx)
        acc_k = (np.vstack(probs).argmax(1) == y_te[:n]).mean() * 100
        acc_b = (np.concatenate(base_pred) == y_te[:n]).mean() * 100
        print(f"      {n:>5}/{len(te_idx):<5}   {C['g']}{acc_k:>12.2f}%{C['x']}   {acc_b:>11.2f}%   "
              f"{infer_s * 1000 / n:>10.3f}")
        time.sleep(0.15)   # paced only so the progress is readable on screen
    P = np.vstack(probs)
    pred, bpred = P.argmax(1), np.concatenate(base_pred)
    ms_per_frame = infer_s * 1000 / len(te_idx)

    # ---------------------------------------------------------------- results
    gate = (pred == s) & (P[:, s] >= args.tau)
    rows = [
        ("Accuracy", accuracy_score(y_te, bpred) * 100, accuracy_score(y_te, pred) * 100, True),
        ("Macro-F1", f1_score(y_te, bpred, average="macro") * 100, f1_score(y_te, pred, average="macro") * 100, True),
        ("ROC-AUC (macro)", roc_auc_score(y_te, baseline.predict_proba(scaler_raw.transform(X_raw[te_idx])),
                                          multi_class="ovr") * 100, roc_auc_score(y_te, P, multi_class="ovr") * 100, True),
        ("False clicks", false_click_rate(y_te, bpred == s, s), false_click_rate(y_te, pred == s, s), False),
        (f"False clicks, gate tau={args.tau:.2f}", None, false_click_rate(y_te, gate, s), False),
    ]
    print(f"\n{C['b']}{'=' * 74}\n  RESULTS on {len(te_idx):,} held-out frames\n{'=' * 74}{C['x']}")
    print(f"  {'metric':<28}{'baseline MLP':>14}{'KineGuard':>14}{'change':>14}")
    for name, b, k, higher in rows:
        if b is None:
            print(f"  {name:<28}{'-':>14}{C['g']}{k:>13.2f}%{C['x']}")
            continue
        d = k - b
        good = d > 0 if higher else d < 0
        print(f"  {name:<28}{b:>13.2f}%{C['g']}{k:>13.2f}%{C['x']}{(C['g'] if good else C['r'])}{d:>+13.2f}{C['x']}")

    recall = (gate & (y_te == s)).sum() / (y_te == s).sum() * 100
    precision = (gate & (y_te == s)).sum() / max(1, gate.sum()) * 100
    print(f"\n  Safety gate tau={args.tau:.2f}: {recall:.2f}% of real strokes still click, "
          f"{precision:.2f}% of clicks are real strokes")
    # timing as in the paper: all test frames in one call (batching spreads the per-call overhead)
    X_te_full = scaler_full.transform(X_full[te_idx])
    t = time.perf_counter()
    model.predict_proba(X_te_full)
    ms_one_pass = (time.perf_counter() - t) * 1000 / len(te_idx)
    print(f"  Time on this laptop: {ms_one_pass:.3f} ms per frame in one pass over all test frames, "
          f"{ms_per_frame:.3f} ms in batches of {args.batch}")
    print(f"  Both are well under the 33.3 ms available per frame at 30 Hz")

    print(f"\n  {C['b']}F1 per phase{C['x']}     {'baseline':>9}  {'KineGuard':>9}")
    fb = f1_score(y_te, bpred, average=None) * 100
    fk = f1_score(y_te, pred, average=None) * 100
    for c in ["D", "P", "S", "H", "R"]:
        i = classes.index(c)
        print(f"  {NAMES[c]:<15}{fb[i]:>9.2f}%  {C['g']}{fk[i]:>8.2f}%{C['x']}")

    order = [classes.index(c) for c in ["D", "P", "S", "H", "R"]]
    cm = confusion_matrix(y_te, pred, labels=order)
    cm_pct = cm / cm.sum(1, keepdims=True) * 100
    print(f"\n  {C['b']}KineGuard confusion matrix{C['x']} (row = recorded phase, % of row)")
    print("  " + " " * 13 + "".join(f"{NAMES[c][:5]:>8}" for c in ["D", "P", "S", "H", "R"]))
    for r, c in enumerate(["D", "P", "S", "H", "R"]):
        cells = "".join((C["g"] if r == k else (C["r"] if v >= 5 else C["d"])) + f"{v:>7.1f}%" + C["x"]
                        for k, v in enumerate(cm_pct[r]))
        print(f"  {NAMES[c]:<13}{cells}")
    print(f"\n{C['b']}{'=' * 74}{C['x']}")


if __name__ == "__main__":
    main()
