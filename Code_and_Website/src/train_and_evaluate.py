"""
Training, Benchmarking, Ablation & HCI Safety Evaluation Pipeline
=================================================================
Author: Nitai Dasa Agrawal (Roll No: 24MCCE02)
Course: Human-Computer Interaction (HCI) - Term Project
"""

from __future__ import annotations
import os
import sys
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    log_loss,
)

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.feature_engineering import (
    PHASE_CODE_TO_NAME,
    PHASE_INDEX_TO_CODE,
    extract_spatial_kinematic_features,
    extract_multiscale_temporal_kinematic_features,
)


def compute_multiclass_brier_and_ece(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> Tuple[float, float, List[Dict]]:
    """
    Computes multi-class Brier score and Expected Calibration Error (ECE) with reliability curve bins.
    """
    n_classes = prob.shape[1]
    y_onehot = label_binarize(y_true, classes=list(range(n_classes)))
    brier = float(np.mean(np.sum((prob - y_onehot) ** 2, axis=1)))

    confidences = np.max(prob, axis=1)
    predictions = np.argmax(prob, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_data = []
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop_in_bin = float(np.mean(in_bin))
        if prop_in_bin > 0:
            acc_in_bin = float(np.mean(accuracies[in_bin]))
            conf_in_bin = float(np.mean(confidences[in_bin]))
            ece += np.abs(acc_in_bin - conf_in_bin) * prop_in_bin
            bins_data.append({
                "bin_center": float((bin_boundaries[i] + bin_boundaries[i + 1]) / 2.0),
                "mean_confidence": conf_in_bin,
                "empirical_accuracy": acc_in_bin,
                "count": int(np.sum(in_bin)),
            })
    return brier, float(ece), bins_data


def compute_midas_touch_metrics(y_true: np.ndarray, prob: np.ndarray, stroke_idx: int = 4) -> Dict:
    """
    Computes the HCI Midas-Touch False Command Rate (FCR): the fraction of non-Stroke frames
    {D, H, P, R} that erroneously trigger an active Stroke (S) command, across confidence gates tau.
    """
    non_stroke_mask = (y_true != stroke_idx)
    stroke_mask = (y_true == stroke_idx)
    raw_preds = np.argmax(prob, axis=1)

    # Default argmax Midas-Touch false trigger rate
    default_fcr = float(np.mean(raw_preds[non_stroke_mask] == stroke_idx))
    default_stroke_recall = float(np.mean(raw_preds[stroke_mask] == stroke_idx))

    threshold_sweep = []
    for tau in np.round(np.linspace(0.30, 0.90, 13), 2):
        # Trigger stroke if argmax is stroke AND P(stroke) >= tau (or if P(stroke) >= tau directly when tau > 0.5)
        triggered = (raw_preds == stroke_idx) & (prob[:, stroke_idx] >= tau)
        fcr = float(np.mean(triggered[non_stroke_mask]))
        s_rec = float(np.mean(triggered[stroke_mask]))
        s_prec = float(np.sum(triggered & stroke_mask) / max(1, np.sum(triggered)))
        threshold_sweep.append({
            "tau": float(tau),
            "midas_false_command_rate_pct": round(fcr * 100, 3),
            "stroke_recall_pct": round(s_rec * 100, 3),
            "stroke_precision_pct": round(s_prec * 100, 3),
        })

    return {
        "default_midas_false_command_rate_pct": round(default_fcr * 100, 3),
        "default_stroke_recall_pct": round(default_stroke_recall * 100, 3),
        "threshold_sweep": threshold_sweep,
    }


def main():
    print("=" * 78)
    print("  NEUROTREE-KINEFUSION HCI MULTIMODAL AGENT: TRAINING & BENCHMARK PIPELINE")
    print("=" * 78)

    data_dir = ROOT_DIR / "data"
    models_dir = ROOT_DIR / "models"
    results_dir = ROOT_DIR / "results"
    for d in (data_dir, models_dir, results_dir):
        d.mkdir(parents=True, exist_ok=True)

    csv_path = data_dir / "gesture_phase_uci_4538.csv"
    if csv_path.exists():
        print(f"[1/6] Loading cached UCI 3D Kinect Gesture Phase dataset from {csv_path}...")
        df_full = pd.read_csv(csv_path)
    else:
        print("[1/6] Fetching UCI 3D Kinect Gesture Phase Segmentation dataset (OpenML ID: 4538)...")
        dataset = fetch_openml(data_id=4538, as_frame=True, parser="auto")
        df_full = dataset.data.copy()
        df_full["Phase"] = dataset.target.astype(str)
        df_full.to_csv(csv_path, index=False)
        print(f"      Saved dataset offline to {csv_path} ({len(df_full)} rows).")

    X_raw = df_full.drop(columns=["Phase"]).to_numpy(dtype=np.float64)
    le = LabelEncoder()
    y = le.fit_transform(df_full["Phase"].to_numpy())
    class_codes = list(le.classes_)  # ['D', 'H', 'P', 'R', 'S']
    print(f"      Dataset Shape: {X_raw.shape} | Classes: {class_codes}")

    # Extract Stage 1 (Spatial Bimanual Coupling) & Stage 2 (Multi-Scale Perceptual Temporal) features
    print("[2/6] Engineering Multi-Scale Bimanual Kinematic Features...")
    X_spatial, spatial_names, spatial_groups = extract_spatial_kinematic_features(X_raw)
    X_short_temp, _, _ = extract_multiscale_temporal_kinematic_features(X_raw, windows=(3, 5))
    X_full, feat_names, feat_groups = extract_multiscale_temporal_kinematic_features(X_raw, windows=(3, 7, 15))
    print(f"      Raw Features: {X_raw.shape[1]} -> Spatial Coupled: {X_spatial.shape[1]} -> Short-Horizon: {X_short_temp.shape[1]} -> Full Multi-Scale: {X_full.shape[1]}")

    # Consistent stratified train/test split indices across all feature representations
    indices = np.arange(len(y))
    tr_idx, te_idx = train_test_split(indices, test_size=0.20, random_state=42, stratify=y)
    y_tr, y_te = y[tr_idx], y[te_idx]

    scaler_raw = StandardScaler()
    X_tr_raw = scaler_raw.fit_transform(X_raw[tr_idx])
    X_te_raw = scaler_raw.transform(X_raw[te_idx])

    scaler_spatial = RobustScaler()
    X_tr_sp = scaler_spatial.fit_transform(X_spatial[tr_idx])
    X_te_sp = scaler_spatial.transform(X_spatial[te_idx])

    scaler_short = RobustScaler()
    X_tr_sh = scaler_short.fit_transform(X_short_temp[tr_idx])
    X_te_sh = scaler_short.transform(X_short_temp[te_idx])

    scaler_full = RobustScaler()
    X_tr_full = scaler_full.fit_transform(X_full[tr_idx])
    X_te_full = scaler_full.transform(X_full[te_idx])

    # -------------------------------------------------------------------------
    # [3/6] Train & Evaluate 6 Benchmark Models
    # -------------------------------------------------------------------------
    print("[3/6] Training and Evaluating Baseline & Proposed Models...")
    models_spec = [
        (
            "Multinomial Logistic Regression (Linear Baseline)",
            LogisticRegression(max_iter=300, random_state=42),
            X_tr_raw,
            X_te_raw,
            "32 Raw 3D Features",
        ),
        (
            "Shallow Random Forest (Depth-8 Baseline)",
            RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
            X_tr_raw,
            X_te_raw,
            "32 Raw 3D Features",
        ),
        (
            "Published MLP Neural Network Baseline (Madeo et al., 2013)",
            MLPClassifier(hidden_layer_sizes=(64,), max_iter=150, random_state=42),
            X_tr_raw,
            X_te_raw,
            "32 Raw 3D Features",
        ),
        (
            "Histogram Gradient Boosting (Raw Telemetry)",
            HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=42),
            X_tr_raw,
            X_te_raw,
            "32 Raw 3D Features",
        ),
        (
            "Week-3 Milestone: Spatial Bimanual-Coupled Ensemble",
            VotingClassifier(
                estimators=[
                    ("et", ExtraTreesClassifier(n_estimators=250, random_state=42, n_jobs=-1)),
                    ("hgb", HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=42)),
                    ("rf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
                ],
                voting="soft",
                weights=[3, 3, 2],
            ),
            X_tr_sp,
            X_te_sp,
            "42 Spatial Bimanual Features",
        ),
        (
            "Proposed NeuroTree-KineFusion Multimodal Agent (Final)",
            VotingClassifier(
                estimators=[
                    ("et", ExtraTreesClassifier(n_estimators=300, max_features="sqrt", random_state=42, n_jobs=-1)),
                    ("hgb", HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=31, random_state=42)),
                    ("rf", RandomForestClassifier(n_estimators=250, max_features="sqrt", random_state=42, n_jobs=-1)),
                    ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=120, early_stopping=True, random_state=42)),
                ],
                voting="soft",
                weights=[3, 3, 2, 1],
            ),
            X_tr_full,
            X_te_full,
            "207 Multi-Scale Spatial-Temporal Features",
        ),
    ]

    benchmark_results = {}
    trained_objects = {}

    for model_name, clf, X_train_mat, X_test_mat, feat_desc in models_spec:
        t_start = time.perf_counter()
        clf.fit(X_train_mat, y_tr)
        train_time_s = time.perf_counter() - t_start

        t_inf_start = time.perf_counter()
        prob = clf.predict_proba(X_test_mat)
        inf_time_total_s = time.perf_counter() - t_inf_start
        preds = np.argmax(prob, axis=1)

        acc = float(accuracy_score(y_te, preds))
        macro_f1 = float(f1_score(y_te, preds, average="macro"))
        weighted_f1 = float(f1_score(y_te, preds, average="weighted"))
        macro_prec = float(precision_score(y_te, preds, average="macro"))
        macro_rec = float(recall_score(y_te, preds, average="macro"))
        roc_auc = float(roc_auc_score(y_te, prob, multi_class="ovr", average="macro"))
        logloss_val = float(log_loss(y_te, prob))
        brier, ece, cal_bins = compute_multiclass_brier_and_ece(y_te, prob)
        midas_info = compute_midas_touch_metrics(y_te, prob, stroke_idx=class_codes.index("S"))
        cm = confusion_matrix(y_te, preds).tolist()
        cm_norm = (confusion_matrix(y_te, preds, normalize="true") * 100.0).round(2).tolist()

        per_class_report = classification_report(
            y_te, preds, target_names=class_codes, output_dict=True
        )

        # ROC curves per class
        y_te_bin = label_binarize(y_te, classes=list(range(len(class_codes))))
        roc_curves_dict = {}
        for c_i, c_code in enumerate(class_codes):
            fpr, tpr, _ = roc_curve(y_te_bin[:, c_i], prob[:, c_i])
            # Downsample to 80 points for compact JSON
            idx_pts = np.linspace(0, len(fpr) - 1, min(80, len(fpr)), dtype=int)
            c_auc = float(roc_auc_score(y_te_bin[:, c_i], prob[:, c_i]))
            roc_curves_dict[c_code] = {
                "fpr": np.round(fpr[idx_pts], 4).tolist(),
                "tpr": np.round(tpr[idx_pts], 4).tolist(),
                "auc": round(c_auc, 4),
            }

        latency_ms_per_frame = (inf_time_total_s * 1000.0) / len(y_te)

        benchmark_results[model_name] = {
            "feature_description": feat_desc,
            "accuracy_pct": round(acc * 100, 2),
            "macro_f1_pct": round(macro_f1 * 100, 2),
            "weighted_f1_pct": round(weighted_f1 * 100, 2),
            "macro_precision_pct": round(macro_prec * 100, 2),
            "macro_recall_pct": round(macro_rec * 100, 2),
            "roc_auc_pct": round(roc_auc * 100, 2),
            "log_loss": round(logloss_val, 4),
            "brier_score": round(brier, 4),
            "ece": round(ece, 4),
            "calibration_bins": cal_bins,
            "midas_touch": midas_info,
            "confusion_matrix": cm,
            "confusion_matrix_norm_pct": cm_norm,
            "per_class": {
                c: {
                    "precision_pct": round(per_class_report[c]["precision"] * 100, 2),
                    "recall_pct": round(per_class_report[c]["recall"] * 100, 2),
                    "f1_pct": round(per_class_report[c]["f1-score"] * 100, 2),
                    "support": int(per_class_report[c]["support"]),
                }
                for c in class_codes
            },
            "roc_curves": roc_curves_dict,
            "train_time_s": round(train_time_s, 2),
            "latency_ms_per_frame": round(latency_ms_per_frame, 4),
            "throughput_fps": round(1000.0 / max(1e-4, latency_ms_per_frame), 1),
        }
        trained_objects[model_name] = (clf, prob, preds)
        print(
            f"      * {model_name:58s} | Acc: {acc*100:6.2f}% | Macro-F1: {macro_f1*100:6.2f}% | AUC: {roc_auc*100:6.2f}% | Midas-FCR: {midas_info['default_midas_false_command_rate_pct']:5.2f}%"
        )

    # -------------------------------------------------------------------------
    # [4/6] Progressive Ablation Study (5 Stages)
    # -------------------------------------------------------------------------
    print("[4/6] Running 5-Stage Progressive Ablation Study...")
    et_raw = ExtraTreesClassifier(n_estimators=250, random_state=42, n_jobs=-1)
    et_raw.fit(X_tr_raw, y_tr)
    p_et_raw = et_raw.predict(X_te_raw)
    prob_et_raw = et_raw.predict_proba(X_te_raw)

    ens_short = VotingClassifier(
        estimators=[
            ("et", ExtraTreesClassifier(n_estimators=250, random_state=42, n_jobs=-1)),
            ("hgb", HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=42)),
            ("rf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
        ],
        voting="soft",
        weights=[3, 3, 2],
    )
    ens_short.fit(X_tr_sh, y_tr)
    p_sh = ens_short.predict(X_te_sh)
    prob_sh = ens_short.predict_proba(X_te_sh)

    ablation_stages = [
        {
            "stage": "Stage 0: Baseline MLP (32 Raw Features)",
            "short_label": "S0: Baseline MLP (32f)",
            "features_count": 32,
            "accuracy_pct": benchmark_results["Published MLP Neural Network Baseline (Madeo et al., 2013)"]["accuracy_pct"],
            "macro_f1_pct": benchmark_results["Published MLP Neural Network Baseline (Madeo et al., 2013)"]["macro_f1_pct"],
            "roc_auc_pct": benchmark_results["Published MLP Neural Network Baseline (Madeo et al., 2013)"]["roc_auc_pct"],
            "midas_fcr_pct": benchmark_results["Published MLP Neural Network Baseline (Madeo et al., 2013)"]["midas_touch"]["default_midas_false_command_rate_pct"],
        },
        {
            "stage": "Stage 1: +Randomized Tree Ensemble (32 Raw Features)",
            "short_label": "S1: +Tree Ensemble (32f)",
            "features_count": 32,
            "accuracy_pct": round(float(accuracy_score(y_te, p_et_raw)) * 100, 2),
            "macro_f1_pct": round(float(f1_score(y_te, p_et_raw, average="macro")) * 100, 2),
            "roc_auc_pct": round(float(roc_auc_score(y_te, prob_et_raw, multi_class="ovr")) * 100, 2),
            "midas_fcr_pct": compute_midas_touch_metrics(y_te, prob_et_raw)["default_midas_false_command_rate_pct"],
        },
        {
            "stage": "Stage 2 (Week-3 Milestone): +Bimanual Spatial Kinematic Coupling (42 Features)",
            "short_label": "S2: +Bimanual Spatial (42f)",
            "features_count": 42,
            "accuracy_pct": benchmark_results["Week-3 Milestone: Spatial Bimanual-Coupled Ensemble"]["accuracy_pct"],
            "macro_f1_pct": benchmark_results["Week-3 Milestone: Spatial Bimanual-Coupled Ensemble"]["macro_f1_pct"],
            "roc_auc_pct": benchmark_results["Week-3 Milestone: Spatial Bimanual-Coupled Ensemble"]["roc_auc_pct"],
            "midas_fcr_pct": benchmark_results["Week-3 Milestone: Spatial Bimanual-Coupled Ensemble"]["midas_touch"]["default_midas_false_command_rate_pct"],
        },
        {
            "stage": "Stage 3: +Micro/Short-Horizon Causal Windows 100ms-166ms (117 Features)",
            "short_label": "S3: +Short Windows (117f)",
            "features_count": int(X_short_temp.shape[1]),
            "accuracy_pct": round(float(accuracy_score(y_te, p_sh)) * 100, 2),
            "macro_f1_pct": round(float(f1_score(y_te, p_sh, average="macro")) * 100, 2),
            "roc_auc_pct": round(float(roc_auc_score(y_te, prob_sh, multi_class="ovr")) * 100, 2),
            "midas_fcr_pct": compute_midas_touch_metrics(y_te, prob_sh)["default_midas_false_command_rate_pct"],
        },
        {
            "stage": "Stage 4 (Final Proposed): +Multi-Scale Perceptual Windows (100/233/500ms) & Neuro-Tree Calibration (207 Features)",
            "short_label": "S4: Full NeuroTree-KineFusion (207f)",
            "features_count": 207,
            "accuracy_pct": benchmark_results["Proposed NeuroTree-KineFusion Multimodal Agent (Final)"]["accuracy_pct"],
            "macro_f1_pct": benchmark_results["Proposed NeuroTree-KineFusion Multimodal Agent (Final)"]["macro_f1_pct"],
            "roc_auc_pct": benchmark_results["Proposed NeuroTree-KineFusion Multimodal Agent (Final)"]["roc_auc_pct"],
            "midas_fcr_pct": benchmark_results["Proposed NeuroTree-KineFusion Multimodal Agent (Final)"]["midas_touch"]["default_midas_false_command_rate_pct"],
        },
    ]

    # -------------------------------------------------------------------------
    # [5/6] Extract Feature Importances & Strict Contiguous Episode Protocol
    # -------------------------------------------------------------------------
    print("[5/6] Computing Feature Importances & Contiguous Episode Generalization...")
    final_ens = trained_objects["Proposed NeuroTree-KineFusion Multimodal Agent (Final)"][0]
    et_fitted = final_ens.named_estimators_["et"]
    rf_fitted = final_ens.named_estimators_["rf"]
    importances = 0.6 * et_fitted.feature_importances_ + 0.4 * rf_fitted.feature_importances_

    top_idx = np.argsort(importances)[::-1][:25]
    top_features = [
        {
            "rank": int(r + 1),
            "feature_name": feat_names[idx],
            "group": feat_groups[idx],
            "importance_pct": round(float(importances[idx]) * 100, 4),
        }
        for r, idx in enumerate(top_idx)
    ]

    # Group-level aggregated importance
    df_imp = pd.DataFrame({"group": feat_groups, "imp": importances})
    group_imp = (
        df_imp.groupby("group", as_index=False)["imp"]
        .sum()
        .sort_values("imp", ascending=False)
    )
    group_importance_summary = [
        {"group": row["group"], "importance_share_pct": round(float(row["imp"]) * 100, 2)}
        for _, row in group_imp.iterrows()
    ]

    # Strict Contiguous Episode Protocol (holding out 100 contiguous frames every 500 frames)
    n_total = len(y)
    block_test_mask = np.zeros(n_total, dtype=bool)
    for start in range(0, n_total, 500):
        block_test_mask[start + 400 : min(start + 500, n_total)] = True
    block_train_mask = ~block_test_mask

    sc_blk_raw = RobustScaler()
    X_blk_tr_raw = sc_blk_raw.fit_transform(X_raw[block_train_mask])
    X_blk_te_raw = sc_blk_raw.transform(X_raw[block_test_mask])
    mlp_blk = MLPClassifier(hidden_layer_sizes=(64,), max_iter=150, random_state=42)
    mlp_blk.fit(X_blk_tr_raw, y[block_train_mask])
    p_blk_base = mlp_blk.predict(X_blk_te_raw)

    sc_blk_full = RobustScaler()
    X_blk_tr_full = sc_blk_full.fit_transform(X_full[block_train_mask])
    X_blk_te_full = sc_blk_full.transform(X_full[block_test_mask])
    ens_blk = VotingClassifier(
        estimators=[
            ("et", ExtraTreesClassifier(n_estimators=250, max_features="sqrt", random_state=42, n_jobs=-1)),
            ("hgb", HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=31, random_state=42)),
            ("rf", RandomForestClassifier(n_estimators=200, max_features="sqrt", random_state=42, n_jobs=-1)),
        ],
        voting="soft",
        weights=[3, 3, 2],
    )
    ens_blk.fit(X_blk_tr_full, y[block_train_mask])
    prob_blk_raw = ens_blk.predict_proba(X_blk_te_full)
    prob_blk_smooth = pd.DataFrame(prob_blk_raw).rolling(window=5, min_periods=1).mean().to_numpy()
    p_blk_imp = np.argmax(prob_blk_smooth, axis=1)

    contiguous_episode_protocol = {
        "baseline_mlp_accuracy_pct": round(float(accuracy_score(y[block_test_mask], p_blk_base)) * 100, 2),
        "baseline_mlp_macro_f1_pct": round(float(f1_score(y[block_test_mask], p_blk_base, average="macro")) * 100, 2),
        "proposed_unsmoothed_accuracy_pct": round(float(accuracy_score(y[block_test_mask], np.argmax(prob_blk_raw, axis=1))) * 100, 2),
        "proposed_causal_smoothed_accuracy_pct": round(float(accuracy_score(y[block_test_mask], p_blk_imp)) * 100, 2),
        "proposed_causal_smoothed_macro_f1_pct": round(float(f1_score(y[block_test_mask], p_blk_imp, average="macro")) * 100, 2),
        "proposed_causal_smoothed_roc_auc_pct": round(float(roc_auc_score(y[block_test_mask], prob_blk_smooth, multi_class="ovr")) * 100, 2),
    }
    print(
        f"      Strict Contiguous Episode Protocol: Baseline MLP = {contiguous_episode_protocol['baseline_mlp_accuracy_pct']:.2f}% -> Proposed + Causal Filter = {contiguous_episode_protocol['proposed_causal_smoothed_accuracy_pct']:.2f}% (AUC: {contiguous_episode_protocol['proposed_causal_smoothed_roc_auc_pct']:.2f}%)"
    )

    # -------------------------------------------------------------------------
    # [6/6] Save Artifacts for Dashboard & Paper Generation
    # -------------------------------------------------------------------------
    print("[6/6] Saving Model Bundle, Benchmark JSON & Sample Interactive Episodes...")
    baseline_mlp_model, base_prob, base_preds = trained_objects["Published MLP Neural Network Baseline (Madeo et al., 2013)"]
    final_model, final_prob, final_preds = trained_objects["Proposed NeuroTree-KineFusion Multimodal Agent (Final)"]

    # Save a lightweight deployment bundle for Streamlit instant interactive inference
    bundle = {
        "class_codes": class_codes,
        "phase_names": PHASE_CODE_TO_NAME,
        "feat_names": feat_names,
        "feat_groups": feat_groups,
        "scaler_raw": scaler_raw,
        "scaler_full": scaler_full,
        "baseline_mlp": baseline_mlp_model,
        "final_agent": final_model,
        "te_idx": te_idx,
        "y_te": y_te,
        "base_prob_te": base_prob,
        "final_prob_te": final_prob,
        "X_raw_sample": X_raw[:600],
        "X_full_sample": X_full[:600],
        "y_sample": y[:600],
    }
    joblib.dump(bundle, models_dir / "kinefusion_bundle.joblib", compress=3)

    summary_payload = {
        "project_metadata": {
            "author": "Nitai Dasa Agrawal",
            "roll_no": "24MCCE02",
            "dataset_name": "UCI 3D Kinect Gesture Phase Segmentation (OpenML ID: 4538)",
            "total_frames": int(len(y)),
            "train_frames": int(len(y_tr)),
            "test_frames": int(len(y_te)),
            "raw_features": 32,
            "engineered_features": 207,
            "classes": {c: int(np.sum(y == idx)) for idx, c in enumerate(class_codes)},
        },
        "headline_improvements": {
            "baseline_model_name": "Published MLP Neural Network Baseline (Madeo et al., 2013)",
            "proposed_model_name": "Proposed NeuroTree-KineFusion Multimodal Agent (Final)",
            "baseline_accuracy_pct": benchmark_results["Published MLP Neural Network Baseline (Madeo et al., 2013)"]["accuracy_pct"],
            "week3_accuracy_pct": benchmark_results["Week-3 Milestone: Spatial Bimanual-Coupled Ensemble"]["accuracy_pct"],
            "proposed_accuracy_pct": benchmark_results["Proposed NeuroTree-KineFusion Multimodal Agent (Final)"]["accuracy_pct"],
            "accuracy_gain_abs_pct": round(
                benchmark_results["Proposed NeuroTree-KineFusion Multimodal Agent (Final)"]["accuracy_pct"]
                - benchmark_results["Published MLP Neural Network Baseline (Madeo et al., 2013)"]["accuracy_pct"],
                2,
            ),
            "baseline_macro_f1_pct": benchmark_results["Published MLP Neural Network Baseline (Madeo et al., 2013)"]["macro_f1_pct"],
            "proposed_macro_f1_pct": benchmark_results["Proposed NeuroTree-KineFusion Multimodal Agent (Final)"]["macro_f1_pct"],
            "macro_f1_gain_abs_pct": round(
                benchmark_results["Proposed NeuroTree-KineFusion Multimodal Agent (Final)"]["macro_f1_pct"]
                - benchmark_results["Published MLP Neural Network Baseline (Madeo et al., 2013)"]["macro_f1_pct"],
                2,
            ),
            "baseline_roc_auc_pct": benchmark_results["Published MLP Neural Network Baseline (Madeo et al., 2013)"]["roc_auc_pct"],
            "proposed_roc_auc_pct": benchmark_results["Proposed NeuroTree-KineFusion Multimodal Agent (Final)"]["roc_auc_pct"],
            "baseline_midas_fcr_pct": benchmark_results["Published MLP Neural Network Baseline (Madeo et al., 2013)"]["midas_touch"]["default_midas_false_command_rate_pct"],
            "proposed_midas_fcr_pct": benchmark_results["Proposed NeuroTree-KineFusion Multimodal Agent (Final)"]["midas_touch"]["default_midas_false_command_rate_pct"],
        },
        "models": benchmark_results,
        "ablation_study": ablation_stages,
        "top_features": top_features,
        "group_importance_summary": group_importance_summary,
        "contiguous_episode_protocol": contiguous_episode_protocol,
    }

    with open(results_dir / "benchmark_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("=" * 78)
    print(f"  PIPELINE COMPLETE! Saved metrics to {results_dir / 'benchmark_metrics.json'}")
    print("=" * 78)


if __name__ == "__main__":
    main()
