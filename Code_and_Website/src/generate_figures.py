"""
Publication-Grade Colorful Figure Generation Pipeline (LaTeX / Computer Modern Styling)
======================================================================================
Author: Nitai Dasa Agrawal (Roll No: 24MCCE02)
Course: Human-Computer Interaction (HCI) - Term Project

Generates 8 high-resolution vector (.pdf) and 300-DPI (.png) figures styled with
formal academic serif / Computer Modern typography (`DejaVu Serif` + `cm` mathtext)
for seamless integration into the compiled LaTeX manuscripts.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT_DIR / "results" / "benchmark_metrics.json"
DATA_PATH = ROOT_DIR / "data" / "gesture_phase_uci_4538.csv"
FIG_DIR = ROOT_DIR / "figures"

# Set formal LaTeX / Computer Modern & Academic Serif styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "TeX Gyre Termes", "Nimbus Roman", "CMU Serif", "DejaVu Serif", "Georgia"],
    "mathtext.fontset": "cm",
    "axes.edgecolor": "#1E293B",
    "axes.linewidth": 0.9,
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.alpha": 0.65,
    "figure.facecolor": "white",
    "axes.facecolor": "#FFFFFF",
    "xtick.direction": "out",
    "ytick.direction": "out",
})


def save_fig(fig: plt.Figure, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{name}.png"
    pdf_path = FIG_DIR / f"{name}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    print(f"  [+] Saved {png_path.name} & {pdf_path.name}")


def plot_fig1_architecture(metrics: dict):
    """Fig 1: System Architecture Diagram of the Proposed Multi-Scale Spatiotemporal Ensemble."""
    # Compact canvas (10.6 x 4.75 in) so that 10.0pt headers & 9.1-9.4pt text render large & crisp
    fig, ax = plt.subplots(figsize=(10.6, 4.75))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 4.75)
    ax.axis("off")

    ax.text(
        5.30, 4.52,
        "System Architecture: Multi-Scale Spatiotemporal Ensemble for Touchless Surgical HCI",
        ha="center", va="center", fontsize=13.0, fontweight="bold", color="#0F172A"
    )
    ax.text(
        5.30, 4.22,
        "Mitigating Midas-Touch False Command Triggers in Sterile Operating Rooms & Assistive Interfaces (30 Hz Kinect)",
        ha="center", va="center", fontsize=10.1, style="italic", color="#334155"
    )

    stages = [
        {
            "x": 0.08, "y": 0.88, "w": 1.92, "h": 3.12,
            "color": "#F8FAFC", "edge": "#1D4ED8", "header": "#1E3A8A",
            "title": "Stage 1: 3D Telemetry\n(30 Hz Kinect, 32-D)",
            "items": [
                "• Kinect 3D Joint Stream",
                "• 32 Raw Channels:",
                r"  $\mathbf{v}_{\mathrm{LH}}, \mathbf{v}_{\mathrm{RH}} \in \mathbb{R}^3$ (Hands)",
                r"  $\mathbf{v}_{\mathrm{LW}}, \mathbf{v}_{\mathrm{RW}} \in \mathbb{R}^3$ (Wrists)",
                "  Head/Spine Speeds",
                "  Scalar Accelerations",
                r"• $N = 9,873$ Frames",
            ],
        },
        {
            "x": 2.18, "y": 0.88, "w": 2.02, "h": 3.12,
            "color": "#F0FDFA", "edge": "#0F766E", "header": "#115E59",
            "title": "Stage 2: Spatiotemporal\nFeatures (207-D)",
            "items": [
                "• Spatial Kinematics:",
                r"  3D Speeds $\|\mathbf{v}_k\|_2$",
                r"  Kinetic Energy $E_{\mathrm{kin}}(t)$",
                r"  Hand-Wrist Ratio $R_{\mathrm{hw}}$",
                "• Sliding Windows:",
                r"  100 ms ($w=3$ Frames)",
                r"  233 ms ($w=7$ Frames)",
                r"  500 ms ($w=15$ Frames)",
            ],
        },
        {
            "x": 4.38, "y": 0.88, "w": 2.02, "h": 3.12,
            "color": "#F5F3FF", "edge": "#6D28D9", "header": "#4C1D95",
            "title": "Stage 3: Calibrated\nHybrid Ensemble",
            "items": [
                "• Median-IQR Scaler",
                "• Soft-Voting Fusion:",
                r"  Extra-Trees ($w_1=3$)",
                r"  HistGradBoost ($w_2=3$)",
                r"  Random Forest ($w_3=2$)",
                r"  2-Layer MLP ($w_4=1$)",
                f"• Acc: {metrics['headline_improvements']['proposed_accuracy_pct']:.2f}% (+{metrics['headline_improvements']['accuracy_gain_abs_pct']:.1f}%)",
                f"• AUC: {metrics['headline_improvements']['proposed_roc_auc_pct']:.2f}%",
            ],
        },
        {
            "x": 6.58, "y": 0.88, "w": 1.88, "h": 3.12,
            "color": "#FFFBEB", "edge": "#B45309", "header": "#78350F",
            "title": "Stage 4: Confidence\nThresholding",
            "items": [
                r"• Posterior $P(y_t \mid \mathbf{x}_t)$:",
                r"  $y_t \in \{\mathrm{D, P, S, H, R}\}$",
                "• Threshold Rule:",
                r"  $P(\mathrm{Stroke}\mid\mathbf{x}_t) \geq \tau$",
                r"  (Threshold $\tau = 0.55$)",
                "• Blocks False Clicks",
                "• FCR: 16.2% → 0.94%",
            ],
        },
        {
            "x": 8.64, "y": 0.88, "w": 1.88, "h": 3.12,
            "color": "#ECFDF5", "edge": "#047857", "header": "#064E3B",
            "title": "Stage 5: Touchless\nSurgical UI Routing",
            "items": [
                "• [S] Stroke:",
                "  Advance 3D MRI Slice",
                "• [H] Hold:",
                "  Zoom / Contrast Lock",
                "• [P] Preparation:",
                "  Hover Pre-Highlight",
                "• [D / R]: Safe Standby",
            ],
        },
    ]

    for st in stages:
        rect = patches.FancyBboxPatch(
            (st["x"], st["y"]), st["w"], st["h"],
            boxstyle="round,pad=0.03,rounding_size=0.09",
            facecolor=st["color"], edgecolor=st["edge"], linewidth=1.7
        )
        ax.add_patch(rect)

        hdr = patches.FancyBboxPatch(
            (st["x"], st["y"] + st["h"] - 0.64), st["w"], 0.64,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=st["header"], edgecolor=st["edge"], linewidth=1.3
        )
        ax.add_patch(hdr)
        ax.text(
            st["x"] + st["w"] / 2, st["y"] + st["h"] - 0.32,
            st["title"], ha="center", va="center", color="white",
            fontsize=10.0, fontweight="bold"
        )

        n_items = len(st["items"])
        step_y = 2.22 / max(n_items, 1)
        y_cursor = st["y"] + st["h"] - 0.86
        for line in st["items"]:
            is_bold = line.startswith("•")
            ax.text(
                st["x"] + 0.07, y_cursor, line,
                ha="left", va="center",
                fontsize=9.4 if is_bold else 9.1,
                fontweight="bold" if is_bold else "normal",
                color="#0F172A" if is_bold else "#1E293B"
            )
            y_cursor -= step_y

    arrow_x_pairs = [(2.01, 2.17), (4.21, 4.37), (6.41, 6.57), (8.47, 8.63)]
    for x0, x1 in arrow_x_pairs:
        ax.annotate(
            "", xy=(x1, 2.44), xytext=(x0, 2.44),
            arrowprops=dict(arrowstyle="->,head_width=0.28,head_length=0.25", lw=2.2, color="#0F172A")
        )

    # Clean horizontal closed-loop feedback path below all boxes
    ax.plot([9.58, 9.58, 1.04, 1.04], [0.86, 0.50, 0.50, 0.86], ls="--", lw=1.7, color="#0F766E")
    ax.annotate(
        "", xy=(1.04, 0.87), xytext=(1.04, 0.62),
        arrowprops=dict(arrowstyle="->,head_width=0.25,head_length=0.24", lw=1.7, color="#0F766E")
    )
    ax.text(
        5.30, 0.18,
        "Closed-Loop Human-Agent Perceptual Feedback: Predictive Hover Highlighting & Confidence Gating Minimize Cognitive Load",
        ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor="#0F766E", lw=1.1)
    )

    save_fig(fig, "fig1_architecture_pipeline")


def plot_fig2_model_comparison(metrics: dict):
    """Fig 2: Grouped Multi-Metric Comparison Across All 6 Evaluated Models."""
    models_dict = metrics["models"]
    short_names = [
        "Logistic Reg.\n(Linear Base)",
        "Shallow RF\n(Depth-8 Base)",
        "Published MLP\n(Madeo et al.)",
        "HistGradBoost\n(Raw 32-D)",
        "Spatial Bimanual\nEnsemble (42-D)",
        "Proposed Agent\n(Multi-Scale 207-D)",
    ]
    full_keys = list(models_dict.keys())

    acc = [models_dict[k]["accuracy_pct"] for k in full_keys]
    f1 = [models_dict[k]["macro_f1_pct"] for k in full_keys]
    wf1 = [models_dict[k]["weighted_f1_pct"] for k in full_keys]
    auc = [models_dict[k]["roc_auc_pct"] for k in full_keys]

    x = np.arange(len(short_names))
    w = 0.19

    fig, ax = plt.subplots(figsize=(13.2, 5.6))
    b1 = ax.bar(x - 1.5 * w, acc, width=w, label="Overall Accuracy (%)", color="#1D4ED8", edgecolor="#0F172A", lw=0.8)
    b2 = ax.bar(x - 0.5 * w, f1, width=w, label="Macro $F_1$-Score (%)", color="#059669", edgecolor="#0F172A", lw=0.8)
    b3 = ax.bar(x + 0.5 * w, wf1, width=w, label="Weighted $F_1$-Score (%)", color="#D97706", edgecolor="#0F172A", lw=0.8)
    b4 = ax.bar(x + 1.5 * w, auc, width=w, label="Macro ROC-AUC (%)", color="#6D28D9", edgecolor="#0F172A", lw=0.8)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.9,
                f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F172A"
            )

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9.4, fontweight="bold", color="#0F172A")
    ax.set_ylim(25, 109)
    ax.set_ylabel("Evaluation Score (%)", fontsize=10.8, fontweight="bold", color="#0F172A")
    ax.set_title(
        r"Comprehensive Benchmark Comparison on UCI 3D Kinect Gesture Phase Dataset ($N = 9,873$ Frames)",
        fontsize=12.5, fontweight="bold", color="#0F172A", pad=12
    )
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper left", ncol=4, frameon=True, facecolor="white", edgecolor="#94A3B8", fontsize=9.2)

    ax.axvspan(4.52, 5.48, color="#ECFDF5", alpha=0.65, zorder=-1)
    ax.annotate(
        f"+{metrics['headline_improvements']['accuracy_gain_abs_pct']:.2f}% Accuracy &\n+{metrics['headline_improvements']['macro_f1_gain_abs_pct']:.2f}% Macro-$F_1$\nvs. Published MLP!",
        xy=(5 - 1.5 * w, acc[-1]), xytext=(3.48, 96.0),
        arrowprops=dict(arrowstyle="->", lw=1.8, color="#047857"),
        fontsize=9.0, fontweight="bold", color="#064E3B",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#D1FAE5", edgecolor="#047857", lw=1.2)
    )

    save_fig(fig, "fig2_model_comparison_bars")


def plot_fig3_ablation(metrics: dict):
    """Fig 3: Progressive 5-Stage Ablation Climb vs Midas-Touch False Command Rate."""
    ablation = metrics["ablation_study"]
    labels = [
        "S0: Baseline\nMLP (32-D)",
        "S1: +Tree\nEns. (32-D)",
        "S2: +Bimanual\nSpatial (42-D)",
        "S3: +Short\nWin. (162-D)",
        "S4: Full Agent\n(207-D Final)",
    ]
    acc = [s["accuracy_pct"] for s in ablation]
    f1 = [s["macro_f1_pct"] for s in ablation]
    auc = [s["roc_auc_pct"] for s in ablation]
    fcr = [s["midas_fcr_pct"] for s in ablation]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.26})

    x = np.arange(len(labels))
    ax1.plot(x, acc, marker="o", lw=2.5, ms=7.5, color="#1D4ED8", label="Overall Accuracy (%)")
    ax1.plot(x, f1, marker="s", lw=2.5, ms=7.5, color="#059669", label=r"Macro $F_1$-Score (%)")
    ax1.plot(x, auc, marker="^", lw=2.2, ms=7.5, ls="--", color="#6D28D9", label="Macro ROC-AUC (%)")

    for i in range(len(x)):
        ax1.text(x[i], acc[i] + 1.8, f"{acc[i]:.1f}%", ha="center", fontsize=8.6, fontweight="bold", color="#1E3A8A")
        ax1.text(x[i], f1[i] - 3.6, f"{f1[i]:.1f}%", ha="center", fontsize=8.4, fontweight="bold", color="#065F46")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.6, fontweight="bold")
    ax1.set_ylim(42, 105)
    ax1.set_ylabel("Classification Performance (%)", fontsize=10.2, fontweight="bold")
    ax1.set_title("(a) Progressive 5-Stage Feature & Ensemble Ablation", fontsize=11.2, fontweight="bold")
    ax1.grid(True)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#94A3B8", fontsize=8.8)

    colors_fcr = ["#BE123C", "#EA580C", "#D97706", "#0284C7", "#059669"]
    bars = ax2.bar(x, fcr, width=0.52, color=colors_fcr, edgecolor="#0F172A", lw=1.0)
    for b in bars:
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2, h + 0.4,
            f"{h:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F172A"
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Stage {i}" for i in range(len(labels))], fontsize=9.0, fontweight="bold")
    ax2.set_ylim(0, max(fcr) * 1.24)
    ax2.set_ylabel("Midas-Touch False Command Rate (%)\n(Lower = Fewer Accidental Clicks)", fontsize=9.8, fontweight="bold")
    ax2.set_title("(b) Collapse of Unintended Stroke Triggers", fontsize=11.2, fontweight="bold")
    ax2.grid(axis="y")

    save_fig(fig, "fig3_ablation_trajectory")


def plot_fig4_confusion_matrices(metrics: dict):
    """Fig 4: Side-by-Side Normalized Confusion Matrices."""
    base_cm = np.array(
        metrics["models"]["Published MLP Neural Network Baseline (Madeo et al., 2013)"]["confusion_matrix_norm_pct"]
    )
    prop_cm = np.array(
        metrics["models"]["Proposed NeuroTree-KineFusion Multimodal Agent (Final)"]["confusion_matrix_norm_pct"]
    )
    phase_labels = ["Rest (D)", "Hold (H)", "Prep (P)", "Retract (R)", "Stroke (S)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.4), gridspec_kw={"wspace": 0.25})

    sns.heatmap(
        base_cm, annot=True, fmt=".1f", cmap="YlOrRd", vmin=0, vmax=100,
        xticklabels=phase_labels, yticklabels=phase_labels, cbar=False,
        annot_kws={"size": 9.2, "weight": "bold"}, ax=ax1, linewidths=0.8, linecolor="white"
    )
    ax1.set_title(
        f"(a) Published Baseline MLP (Madeo et al., 2013)\nAccuracy = {metrics['headline_improvements']['baseline_accuracy_pct']:.2f}% | Macro-$F_1$ = {metrics['headline_improvements']['baseline_macro_f1_pct']:.2f}%",
        fontsize=10.6, fontweight="bold", color="#881337", pad=10
    )
    ax1.set_xlabel("Predicted Gesture Phase (%)", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Ground-Truth Gesture Phase", fontsize=9.8, fontweight="bold")

    sns.heatmap(
        prop_cm, annot=True, fmt=".1f", cmap="YlGnBu", vmin=0, vmax=100,
        xticklabels=phase_labels, yticklabels=phase_labels, cbar=True,
        annot_kws={"size": 9.2, "weight": "bold"}, ax=ax2, linewidths=0.8, linecolor="white"
    )
    ax2.set_title(
        f"(b) Proposed Spatiotemporal Ensemble (207-D)\nAccuracy = {metrics['headline_improvements']['proposed_accuracy_pct']:.2f}% | Macro-$F_1$ = {metrics['headline_improvements']['proposed_macro_f1_pct']:.2f}%",
        fontsize=10.6, fontweight="bold", color="#064E3B", pad=10
    )
    ax2.set_xlabel("Predicted Gesture Phase (%)", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Ground-Truth Gesture Phase", fontsize=9.8, fontweight="bold")

    save_fig(fig, "fig4_confusion_matrices")


def plot_fig5_roc_and_calibration(metrics: dict):
    """Fig 5: One-vs-Rest Multi-Class ROC Curves and Probability Calibration Reliability Curves."""
    prop_model = metrics["models"]["Proposed NeuroTree-KineFusion Multimodal Agent (Final)"]
    base_model = metrics["models"]["Published MLP Neural Network Baseline (Madeo et al., 2013)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), gridspec_kw={"wspace": 0.25})

    phase_colors = {
        "D": ("#0F172A", "Rest / Dormant (D)"),
        "H": ("#1D4ED8", "Hold / Sustained (H)"),
        "P": ("#D97706", "Preparation (P)"),
        "R": ("#6D28D9", "Retraction (R)"),
        "S": ("#059669", "Stroke / Command (S)"),
    }

    for code, (col, label_str) in phase_colors.items():
        rc = prop_model["roc_curves"][code]
        ax1.plot(
            rc["fpr"], rc["tpr"], lw=2.2, color=col,
            label=f"{label_str} (AUC = {rc['auc']:.4f})"
        )

    base_s = base_model["roc_curves"]["S"]
    ax1.plot(
        base_s["fpr"], base_s["tpr"], lw=2.0, ls=":", color="#BE123C",
        label=f"Baseline MLP Stroke (AUC = {base_s['auc']:.4f})"
    )
    ax1.plot([0, 1], [0, 1], lw=1.1, ls="--", color="#64748B")
    ax1.set_xlim(-0.01, 1.01)
    ax1.set_ylim(-0.01, 1.02)
    ax1.set_xlabel(r"False Positive Rate ($1 - \mathrm{Specificity}$)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("True Positive Rate (Sensitivity)", fontsize=10, fontweight="bold")
    ax1.set_title(
        f"(a) Multi-Class One-vs-Rest ROC Curves\n(Proposed Macro AUC = {prop_model['roc_auc_pct']:.2f}%)",
        fontsize=10.8, fontweight="bold"
    )
    ax1.grid(True)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#94A3B8", fontsize=8.4)

    ax2.plot([0, 1], [0, 1], ls="--", lw=1.4, color="#64748B", label="Perfect Calibration Ideal")
    for m_label, m_data, col, mk in [
        (
            f"Proposed Agent (Brier = {prop_model['brier_score']:.3f})",
            prop_model, "#059669", "o"
        ),
        (
            f"Spatial Bimanual Ensemble (Brier = {metrics['models']['Week-3 Milestone: Spatial Bimanual-Coupled Ensemble']['brier_score']:.3f})",
            metrics["models"]["Week-3 Milestone: Spatial Bimanual-Coupled Ensemble"], "#1D4ED8", "s"
        ),
        (
            f"Baseline MLP (Brier = {base_model['brier_score']:.3f})",
            base_model, "#BE123C", "^"
        ),
    ]:
        bins = m_data["calibration_bins"]
        confs = [b["mean_confidence"] for b in bins]
        accs = [b["empirical_accuracy"] for b in bins]
        ax2.plot(confs, accs, marker=mk, lw=2.2, ms=6.5, color=col, label=m_label)

    ax2.set_xlim(0.2, 1.02)
    ax2.set_ylim(0.2, 1.02)
    ax2.set_xlabel(r"Mean Predicted Posterior Confidence $P(\hat{y}_t \mid \mathbf{x}_t)$", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Empirical Fraction Correct", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Reliability & Multi-Class Brier Score Analysis", fontsize=10.8, fontweight="bold")
    ax2.grid(True)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#94A3B8", fontsize=8.5)

    save_fig(fig, "fig5_roc_and_calibration")


def plot_fig6_kinematic_phase_space():
    """Fig 6: Bimanual Kinematic Phase-Space & Real 30Hz Gesture Stream Trajectory Ribbon."""
    df = pd.read_csv(DATA_PATH)
    X_raw = df.drop(columns=["Phase"]).to_numpy(dtype=np.float64)
    phases = df["Phase"].to_numpy()

    lh_speed = np.sqrt(np.sum(X_raw[:, 0:3] ** 2, axis=1))
    rh_speed = np.sqrt(np.sum(X_raw[:, 3:6] ** 2, axis=1))
    bimanual_speed = np.log1p((lh_speed + rh_speed) * 100.0)
    bimanual_accel = np.log1p((np.abs(X_raw[:, 26]) + np.abs(X_raw[:, 27])) * 1000.0)

    fig = plt.figure(figsize=(13.6, 5.2))
    gs = GridSpec(1, 2, width_ratios=[1.08, 1.32], wspace=0.24, figure=fig)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    color_map = {"D": "#64748B", "P": "#D97706", "S": "#059669", "H": "#1D4ED8", "R": "#6D28D9"}
    label_map = {
        "D": "Rest (D)", "P": "Prep (P)",
        "S": "Stroke (S)", "H": "Hold (H)", "R": "Retract (R)"
    }

    df_plot = pd.DataFrame({
        "Phase": [label_map[p] for p in phases],
        "LogSpeed": bimanual_speed,
        "LogAccel": bimanual_accel,
        "Code": phases,
    })
    order_labels = ["Rest (D)", "Hold (H)", "Prep (P)", "Retract (R)", "Stroke (S)"]
    pal_list = ["#64748B", "#1D4ED8", "#D97706", "#6D28D9", "#059669"]

    sns.violinplot(
        data=df_plot, x="Phase", y="LogSpeed", hue="Phase", order=order_labels,
        palette=pal_list, inner="quartile", cut=0, legend=False, ax=ax1
    )
    ax1.set_xlabel("Communicative Gesture Phase", fontsize=10, fontweight="bold")
    ax1.set_ylabel(r"Log-Scaled Bimanual Speed $\ln(1 + 100\|\mathbf{v}\|_2)$", fontsize=9.8, fontweight="bold")
    ax1.set_title("(a) Instantaneous Velocity Distribution Overlap", fontsize=10.8, fontweight="bold")
    ax1.grid(axis="y")

    ep_start, ep_end = 150, 400
    t_sec = np.arange(ep_start, ep_end) / 30.0
    ep_speed = bimanual_speed[ep_start:ep_end]
    ep_accel = bimanual_accel[ep_start:ep_end]
    ep_phases = phases[ep_start:ep_end]

    ax2.plot(t_sec, ep_speed, lw=2.0, color="#0F172A", label="Bimanual 3D Speed Norm")
    ax2.plot(t_sec, ep_accel, lw=1.5, ls="--", color="#BE123C", alpha=0.85, label="Bimanual Scalar Acceleration")

    seen_labels = set()
    for i in range(len(t_sec) - 1):
        p_code = ep_phases[i]
        lbl = label_map[p_code] if p_code not in seen_labels else None
        seen_labels.add(p_code)
        ax2.axvspan(t_sec[i], t_sec[i + 1], color=color_map[p_code], alpha=0.22, label=lbl)

    ax2.set_xlim(t_sec[0], t_sec[-1])
    ax2.set_xlabel("Time in 30 Hz Kinect Telemetry Stream (s)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Normalized Kinematic Magnitude", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Continuous 30 Hz Gesture Stream & Phase Transitions", fontsize=10.8, fontweight="bold")
    ax2.grid(True)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=True, facecolor="white", edgecolor="#94A3B8")

    save_fig(fig, "fig6_kinematic_phase_space")


def plot_fig7_feature_importance(metrics: dict):
    """Fig 7: Top-15 Engineered Features & Aggregated Feature Modality Share."""
    top_feats = metrics["top_features"][:15][::-1]
    group_summary = metrics["group_importance_summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.4), gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.64})

    group_colors = {
        "Macro-Temporal Window (500ms)": "#1D4ED8",
        "Meso-Temporal Window (233ms)": "#059669",
        "Micro-Temporal Window (100ms)": "#0284C7",
        "Spatial Bimanual Coupling": "#6D28D9",
        "Raw 3D Kinect Telemetry": "#D97706",
        "Causal Kinematic Jerk Differentials": "#BE123C",
    }

    names = [f["feature_name"] for f in top_feats]
    vals = [f["importance_pct"] for f in top_feats]
    cols = [group_colors.get(f["group"], "#64748B") for f in top_feats]

    bars = ax1.barh(np.arange(len(names)), vals, color=cols, edgecolor="#0F172A", height=0.66, lw=0.8)
    for b in bars:
        w = b.get_width()
        ax1.text(w + 0.025, b.get_y() + b.get_height() / 2, f"{w:.2f}%", va="center", fontsize=8.0, fontweight="bold")

    ax1.set_yticks(np.arange(len(names)))
    ax1.set_yticklabels(names, fontsize=8.3, fontweight="bold")
    ax1.set_xlim(0, max(vals) * 1.19)
    ax1.set_xlabel("Relative Ensemble Feature Importance (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title("(a) Top-15 Most Informative Engineered Features", fontsize=10.8, fontweight="bold")
    ax1.grid(axis="x")

    g_names = [g["group"] for g in group_summary][::-1]
    g_shares = [g["importance_share_pct"] for g in group_summary][::-1]
    g_cols = [group_colors.get(g, "#64748B") for g in g_names]

    b2 = ax2.barh(np.arange(len(g_names)), g_shares, color=g_cols, edgecolor="#0F172A", height=0.56, lw=0.8)
    for b in b2:
        w = b.get_width()
        ax2.text(w + 0.6, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.6, fontweight="bold")

    ax2.set_yticks(np.arange(len(g_names)))
    ax2.set_yticklabels(g_names, fontsize=8.6, fontweight="bold")
    ax2.set_xlim(0, max(g_shares) * 1.22)
    ax2.set_xlabel("Cumulative Importance Share (%)", fontsize=9.8, fontweight="bold")
    ax2.set_title("(b) Predictive Contribution by Feature Modality", fontsize=10.8, fontweight="bold")
    ax2.grid(axis="x")

    save_fig(fig, "fig7_feature_importance")


def plot_fig8_midas_touch_pareto(metrics: dict):
    """Fig 8: Midas-Touch Confidence Threshold Sweep & Per-Class F1 Gains."""
    prop_model = metrics["models"]["Proposed NeuroTree-KineFusion Multimodal Agent (Final)"]
    base_model = metrics["models"]["Published MLP Neural Network Baseline (Madeo et al., 2013)"]

    sweep = prop_model["midas_touch"]["threshold_sweep"]
    taus = [pt["tau"] for pt in sweep]
    fcr = [pt["midas_false_command_rate_pct"] for pt in sweep]
    s_rec = [pt["stroke_recall_pct"] for pt in sweep]
    s_prec = [pt["stroke_precision_pct"] for pt in sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2), gridspec_kw={"wspace": 0.38})

    ax1_twin = ax1.twinx()
    l1 = ax1.plot(taus, fcr, marker="o", lw=2.4, color="#BE123C", label="Midas-Touch False Command Rate (%) [Left]")
    l2 = ax1_twin.plot(taus, s_prec, marker="s", lw=2.2, color="#059669", label="Stroke Command Precision (%) [Right]")
    l3 = ax1_twin.plot(taus, s_rec, marker="^", lw=2.0, ls="--", color="#1D4ED8", label="Stroke Command Recall (%) [Right]")

    ax1.axvline(0.55, color="#B45309", ls="--", lw=1.6)
    ax1.text(
        0.565, 1.2,
        r"Gate $\tau = 0.55$" + "\nFCR 0.94%\nPrecision 97.6%",
        fontsize=8.3, fontweight="bold", color="#78350F",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEF3C7", edgecolor="#B45309")
    )

    ax1.set_xlabel(r"HCI Agent Stroke Confidence Threshold ($\tau$)", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Midas-Touch False Command Rate (%)", fontsize=9.8, fontweight="bold", color="#BE123C")
    ax1_twin.set_ylabel("Stroke Command Precision / Recall (%)", fontsize=9.8, fontweight="bold", color="#0F172A")
    ax1.set_title(r"(a) Confidence Gate ($\tau$) Safety-Responsiveness Curve", fontsize=10.8, fontweight="bold")
    ax1.grid(True)

    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="lower left", frameon=True, facecolor="white", edgecolor="#94A3B8", fontsize=7.9)

    codes = ["D", "H", "P", "R", "S"]
    p_names = ["Rest (D)", "Hold (H)", "Prep (P)", "Retract (R)", "Stroke (S)"]
    base_f1s = [base_model["per_class"][c]["f1_pct"] for c in codes]
    prop_f1s = [prop_model["per_class"][c]["f1_pct"] for c in codes]

    x = np.arange(len(codes))
    w = 0.35
    b_base = ax2.bar(x - w / 2, base_f1s, width=w, color="#E11D48", edgecolor="#0F172A", lw=0.8, label="Published Baseline MLP")
    b_prop = ax2.bar(x + w / 2, prop_f1s, width=w, color="#059669", edgecolor="#0F172A", lw=0.8, label="Proposed Spatiotemporal Ensemble")

    for b in b_base:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%", ha="center", fontsize=7.8, fontweight="bold", color="#881337")
    for b in b_prop:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%", ha="center", fontsize=7.8, fontweight="bold", color="#064E3B")

    ax2.set_xticks(x)
    ax2.set_xticklabels(p_names, fontsize=9.2, fontweight="bold")
    ax2.set_ylim(0, 118)
    ax2.set_ylabel(r"Per-Class $F_1$-Score (%)", fontsize=9.8, fontweight="bold")
    gain = lambda c: prop_model["per_class"][c]["f1_pct"] - base_model["per_class"][c]["f1_pct"]  # noqa: E731
    ax2.set_title(rf"(b) Per-Class $F_1$ Gains (Hold +{gain('H'):.1f}%, Retract +{gain('R'):.1f}%)", fontsize=10.8, fontweight="bold")
    ax2.grid(axis="y")
    ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#94A3B8", fontsize=8.2)

    save_fig(fig, "fig8_midas_touch_pareto")


def main():
    print("=" * 72)
    print("  GENERATING 8 FORMAL LATEX-STYLED COLORFUL FIGURES (300 DPI PNG + PDF)")
    print("=" * 72)
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    plot_fig1_architecture(metrics)
    plot_fig2_model_comparison(metrics)
    plot_fig3_ablation(metrics)
    plot_fig4_confusion_matrices(metrics)
    plot_fig5_roc_and_calibration(metrics)
    plot_fig6_kinematic_phase_space()
    plot_fig7_feature_importance(metrics)
    plot_fig8_midas_touch_pareto(metrics)
    print("=" * 72)


if __name__ == "__main__":
    main()
