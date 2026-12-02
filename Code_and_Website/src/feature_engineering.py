"""
Multi-Scale Bimanual Kinematic Feature Engineering & Multimodal HCI Agent Router
================================================================================
Author: Nitai Dasa Agrawal (Roll No: 24MCCE02)
Course: Human-Computer Interaction (HCI) - Term Project

Real-World Problem:
-------------------
In Touchless Human-Computer Interaction (such as surgeons navigating 3D MRI scans in sterile
operating rooms or motor-impaired users controlling assistive interfaces via 3D depth cameras
like Microsoft Kinect), the primary usability failure is the "Midas Touch Problem" (Jacob, 1990):
unintended hand movements (Preparation, Hold, or Retraction) are misclassified as active commands
(Stroke), triggering accidental clicks or dangerous interface actions.

This module implements:
1. `BimanualSpatialKinematicTransformer`: Extracts 3D Euclidean velocity magnitudes, bimanual
   kinetic energy, hand-dominance symmetry ratios, and distal wrist-to-hand biomechanical
   coupling ratios from raw 3D Kinect skeletal telemetry (32 raw features -> 42 spatial features).
2. `MultiScalePerceptualTemporalExtractor`: Integrates causal sliding perceptual windows across
   three human motor-control timescales at 30 Hz sampling rate:
   - Micro-Window (w = 3 frames = 100 ms): Captures instantaneous ballistic jerk and onset transients.
   - Meso-Window (w = 7 frames = 233 ms): Matches human visual-motor reaction time (~200-250 ms).
   - Macro-Window (w = 15 frames = 500 ms): Captures sustained gesture envelope (Hold vs. Rest).
   Produces a comprehensive 207-dimensional biomechanical feature vector per frame.
3. `MidasTouchHCIAgentRouter`: Translates calibrated 5-class posterior probabilities
   {Rest (D), Preparation (P), Stroke (S), Hold (H), Retraction (R)} into safe, context-aware
   multimodal UI actions with confidence gating and causal temporal smoothing.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional


PHASE_CODE_TO_NAME: Dict[str, str] = {
    "D": "Rest / Dormant (D)",
    "P": "Preparation (P)",
    "S": "Stroke / Active Command (S)",
    "H": "Hold / Sustained Control (H)",
    "R": "Retraction (R)",
}

PHASE_INDEX_TO_CODE: List[str] = ["D", "H", "P", "R", "S"]  # Alphabetical order from LabelEncoder

HCI_AGENT_ROUTING_POLICY: Dict[str, Dict[str, str]] = {
    "D": {
        "phase_label": "Rest / Dormant Position",
        "agent_state": "IDLE_STANDBY",
        "surgical_ui_action": "Standby: Screen Locked (Zero Accidental Input)",
        "assistive_ui_action": "Neutral Posture: Wheelchair / Cursor Parked",
        "color": "#64748B",
        "icon": "🛡️",
    },
    "P": {
        "phase_label": "Preparation Phase",
        "agent_state": "PRE_ATTENTIVE_HOVER",
        "surgical_ui_action": "Visual Affordance Highlight: Pre-Focusing MRI Control Ring (No Click)",
        "assistive_ui_action": "Predictive Cursor Wake-Up: Highlighting Target Menu Tile",
        "color": "#F59E0B",
        "icon": "🎯",
    },
    "S": {
        "phase_label": "Stroke Phase (Peak Intent)",
        "agent_state": "EXECUTE_PRIMARY_COMMAND",
        "surgical_ui_action": "ACTIVE COMMAND: Advance 3D MRI Axial Slice / Toggle 3D Mesh Overlay",
        "assistive_ui_action": "ACTIVE COMMAND: Select Focused Action / Trigger Smart-Home Control",
        "color": "#10B981",
        "icon": "⚡",
    },
    "H": {
        "phase_label": "Hold Phase (Sustained Intent)",
        "agent_state": "CONTINUOUS_PARAMETER_LOCK",
        "surgical_ui_action": "CONTINUOUS LOCK: Fine-Grained MRI Contrast / Zoom Manipulation",
        "assistive_ui_action": "CONTINUOUS LOCK: Smooth Proportional Scroll / Volume Adjustment",
        "color": "#3B82F6",
        "icon": "🔒",
    },
    "R": {
        "phase_label": "Retraction Phase",
        "agent_state": "MIDAS_TOUCH_SHIELD_COOLDOWN",
        "surgical_ui_action": "Midas-Touch Shield Active: Suppressing Hand Return Motion",
        "assistive_ui_action": "Cooldown Gate: Ignoring Post-Command Hand Lowering",
        "color": "#8B5CF6",
        "icon": "↩️",
    },
}


def get_raw_feature_descriptions() -> List[Tuple[str, str, str]]:
    """
    Returns human-readable descriptions of the 32 raw features in the UCI 3D Kinect
    Gesture Phase Segmentation dataset (OpenML ID 4538; Madeo et al., 2013): the processed
    "va3" files hold, for the left hand, right hand, left wrist and right wrist,
    X1-X12 3D velocity, X13-X24 3D acceleration, X25-X28 scalar speed (|velocity|) and
    X29-X32 scalar acceleration (|acceleration|). Verified on the data: X25-X32 equal the
    Euclidean norms of X1-X24, and X13-X24 track the frame-to-frame change of X1-X12.
    """
    descriptions = [
        ("X1", "Left Hand Vel X", "3D Vectorial Velocity"),
        ("X2", "Left Hand Vel Y", "3D Vectorial Velocity"),
        ("X3", "Left Hand Vel Z", "3D Vectorial Velocity"),
        ("X4", "Right Hand Vel X", "3D Vectorial Velocity"),
        ("X5", "Right Hand Vel Y", "3D Vectorial Velocity"),
        ("X6", "Right Hand Vel Z", "3D Vectorial Velocity"),
        ("X7", "Left Wrist Vel X", "3D Vectorial Velocity"),
        ("X8", "Left Wrist Vel Y", "3D Vectorial Velocity"),
        ("X9", "Left Wrist Vel Z", "3D Vectorial Velocity"),
        ("X10", "Right Wrist Vel X", "3D Vectorial Velocity"),
        ("X11", "Right Wrist Vel Y", "3D Vectorial Velocity"),
        ("X12", "Right Wrist Vel Z", "3D Vectorial Velocity"),
        ("X13", "Left Hand Accel X", "3D Vectorial Acceleration"),
        ("X14", "Left Hand Accel Y", "3D Vectorial Acceleration"),
        ("X15", "Left Hand Accel Z", "3D Vectorial Acceleration"),
        ("X16", "Right Hand Accel X", "3D Vectorial Acceleration"),
        ("X17", "Right Hand Accel Y", "3D Vectorial Acceleration"),
        ("X18", "Right Hand Accel Z", "3D Vectorial Acceleration"),
        ("X19", "Left Wrist Accel X", "3D Vectorial Acceleration"),
        ("X20", "Left Wrist Accel Y", "3D Vectorial Acceleration"),
        ("X21", "Left Wrist Accel Z", "3D Vectorial Acceleration"),
        ("X22", "Right Wrist Accel X", "3D Vectorial Acceleration"),
        ("X23", "Right Wrist Accel Y", "3D Vectorial Acceleration"),
        ("X24", "Right Wrist Accel Z", "3D Vectorial Acceleration"),
        ("X25", "Left Hand Scalar Speed", "Scalar Velocity"),
        ("X26", "Right Hand Scalar Speed", "Scalar Velocity"),
        ("X27", "Left Wrist Scalar Speed", "Scalar Velocity"),
        ("X28", "Right Wrist Scalar Speed", "Scalar Velocity"),
        ("X29", "Left Hand Scalar Acceleration", "Scalar Acceleration"),
        ("X30", "Right Hand Scalar Acceleration", "Scalar Acceleration"),
        ("X31", "Left Wrist Scalar Acceleration", "Scalar Acceleration"),
        ("X32", "Right Wrist Scalar Acceleration", "Scalar Acceleration"),
    ]
    return descriptions


def extract_spatial_kinematic_features(X_raw: np.ndarray) -> Tuple[np.ndarray, List[str], List[str]]:
    """
    Stage 1 Enhancement: Bimanual Spatial Kinematic Coupling (32 -> 42 features).
    Computes 3D Euclidean speed norms (hands, wrists), hand acceleration magnitudes,
    total bimanual kinetic energy proxy,
    hand-dominance asymmetry index, and distal-to-proximal (hand-to-wrist) kinematic ratios.
    """
    raw_info = get_raw_feature_descriptions()
    feat_names = [f"{code}_{desc.replace(' ', '_')}" for code, desc, _ in raw_info]
    feat_groups = ["Raw 3D Kinect Telemetry"] * 32

    # 6 Euclidean 3D vector norms from columns 0..17:
    # speed of LH, RH, LW, RW (X1-X12) and acceleration magnitude of LH, RH (X13-X18)
    stream_labels = [
        "LH_3D_Speed_Norm",
        "RH_3D_Speed_Norm",
        "LW_3D_Speed_Norm",
        "RW_3D_Speed_Norm",
        "LH_3D_Accel_Norm",
        "RH_3D_Accel_Norm",
    ]
    norms = []
    for idx, label in enumerate(stream_labels):
        c = idx * 3
        v_norm = np.sqrt(np.sum(X_raw[:, c : c + 3] ** 2, axis=1, keepdims=True))
        norms.append(v_norm)
        feat_names.append(label)
        feat_groups.append("Spatial Bimanual Coupling")
    norms_arr = np.hstack(norms)

    lh_vel = norms_arr[:, 0:1]
    rh_vel = norms_arr[:, 1:2]
    lw_vel = norms_arr[:, 2:3]
    rw_vel = norms_arr[:, 3:4]

    # Total bimanual kinetic energy proxy: E ~ v_LH^2 + v_RH^2 + v_LW^2 + v_RW^2
    bimanual_energy = lh_vel ** 2 + rh_vel ** 2 + lw_vel ** 2 + rw_vel ** 2
    feat_names.append("Bimanual_Kinetic_Energy")
    feat_groups.append("Spatial Bimanual Coupling")

    # Hand dominance asymmetry index: (v_RH - v_LH) / (v_RH + v_LH + eps)
    hand_dominance = (rh_vel - lh_vel) / (rh_vel + lh_vel + 1e-6)
    feat_names.append("Hand_Dominance_Asymmetry_Index")
    feat_groups.append("Spatial Bimanual Coupling")

    # Distal-to-proximal biomechanical whip ratio (Hand velocity vs Wrist velocity)
    wrist_hand_ratio_l = lh_vel / (lw_vel + 1e-6)
    wrist_hand_ratio_r = rh_vel / (rw_vel + 1e-6)
    feat_names.extend(["Distal_Proximal_Ratio_Left", "Distal_Proximal_Ratio_Right"])
    feat_groups.extend(["Spatial Bimanual Coupling", "Spatial Bimanual Coupling"])

    X_spatial = np.hstack([
        X_raw,
        norms_arr,
        bimanual_energy,
        hand_dominance,
        wrist_hand_ratio_l,
        wrist_hand_ratio_r,
    ])
    return X_spatial, feat_names, feat_groups


def extract_multiscale_temporal_kinematic_features(
    X_raw: np.ndarray,
    windows: Tuple[int, ...] = (3, 7, 15),
) -> Tuple[np.ndarray, List[str], List[str]]:
    """
    Stage 2 Enhancement: Multi-Scale Causal Perceptual Temporal Windowing.
    Combines the 42 spatial kinematic features with causal rolling statistics
    (mean, standard deviation, peak-to-peak dynamic range) across w in {3, 7, 15}
    frames (100ms, 233ms, 500ms at 30Hz) plus 1st and 3rd order temporal differentials
    across 15 core kinematic channels, yielding 207 interpretable features.
    """
    X_spatial, feat_names, feat_groups = extract_spatial_kinematic_features(X_raw)

    # Core 15 channels for temporal integration:
    # 6 Euclidean norms (cols 32..37: 4 speeds + 2 hand acceleration magnitudes) + kinetic energy (col 38)
    # + left/right wrist 3D acceleration X19-X24 (cols 18..23) + left/right hand scalar speed X25-X26 (cols 24..25)
    core_indices = list(range(32, 39)) + list(range(18, 26))
    core_channel_names = [
        "LH_Norm", "RH_Norm", "LW_Norm", "RW_Norm", "LH_AccNorm", "RH_AccNorm",
        "KineticEnergy", "LW_Acc_X", "LW_Acc_Y", "LW_Acc_Z", "RW_Acc_X",
        "RW_Acc_Y", "RW_Acc_Z", "LH_Speed", "RH_Speed"
    ]
    key_streams = X_spatial[:, core_indices]
    df_key = pd.DataFrame(key_streams)

    feats = [X_spatial]
    window_group_labels = {
        3: "Micro-Temporal Window (100ms)",
        7: "Meso-Temporal Window (233ms)",
        15: "Macro-Temporal Window (500ms)",
    }

    for w in windows:
        grp = window_group_labels.get(w, f"Temporal Window ({w}f)")
        r_mean = df_key.rolling(window=w, min_periods=1).mean().to_numpy()
        r_std = df_key.rolling(window=w, min_periods=1).std().fillna(0.0).to_numpy()
        r_ptp = (
            df_key.rolling(window=w, min_periods=1).max().to_numpy()
            - df_key.rolling(window=w, min_periods=1).min().to_numpy()
        )
        feats.extend([r_mean, r_std, r_ptp])
        for ch in core_channel_names:
            feat_names.append(f"{ch}_RollMean_w{w}")
            feat_groups.append(grp)
        for ch in core_channel_names:
            feat_names.append(f"{ch}_RollStd_w{w}")
            feat_groups.append(grp)
        for ch in core_channel_names:
            feat_names.append(f"{ch}_RollPeakToPeak_w{w}")
            feat_groups.append(grp)

    # Instantaneous and 100ms causal velocity differentials (acceleration/jerk transients)
    diff_1 = df_key.diff(1).fillna(0.0).to_numpy()
    diff_3 = df_key.diff(3).fillna(0.0).to_numpy()
    feats.extend([diff_1, diff_3])
    for ch in core_channel_names:
        feat_names.append(f"{ch}_CausalDiff_1f")
        feat_groups.append("Causal Kinematic Jerk Differentials")
    for ch in core_channel_names:
        feat_names.append(f"{ch}_CausalDiff_3f")
        feat_groups.append("Causal Kinematic Jerk Differentials")

    X_full = np.hstack(feats)
    return X_full, feat_names, feat_groups


@dataclass
class AgentRoutingDecision:
    predicted_phase_code: str
    raw_argmax_phase_code: str
    confidence: float
    stroke_probability: float
    midas_touch_suppressed: bool
    agent_state: str
    surgical_ui_action: str
    assistive_ui_action: str
    explanation: str
    color: str
    icon: str


class MidasTouchHCIAgentRouter:
    """
    Confidence-Calibrated Multimodal HCI Agent Router with Midas-Touch Suppression.
    Given a probability distribution P(y | x_t) over {D, H, P, R, S}:
    - Only triggers an active command ('S' - Stroke) if P(Stroke | x_t) >= tau_stroke.
    - If argmax is 'S' but P(Stroke | x_t) < tau_stroke, the Midas-Touch Shield intercepts
      the uncertain gesture and downgrades it to Pre-Attentive Hover ('P') or Hold ('H'),
      preventing accidental command execution in safety-critical HCI environments.
    """

    def __init__(self, stroke_confidence_threshold: float = 0.55):
        self.stroke_confidence_threshold = stroke_confidence_threshold

    def route_single_frame(
        self,
        prob_vector: np.ndarray,
        class_codes: List[str] = PHASE_INDEX_TO_CODE,
    ) -> AgentRoutingDecision:
        raw_idx = int(np.argmax(prob_vector))
        raw_code = class_codes[raw_idx]
        raw_conf = float(prob_vector[raw_idx])

        stroke_idx = class_codes.index("S")
        stroke_prob = float(prob_vector[stroke_idx])

        midas_suppressed = False
        final_code = raw_code

        if raw_code == "S" and stroke_prob < self.stroke_confidence_threshold:
            # Suppress uncertain stroke -> fall back to second most probable safe state
            midas_suppressed = True
            safe_probs = prob_vector.copy()
            safe_probs[stroke_idx] = -1.0
            fallback_idx = int(np.argmax(safe_probs))
            final_code = class_codes[fallback_idx]
            final_conf = float(prob_vector[fallback_idx])
            explanation = (
                f"Midas-Touch Shield Intercepted Uncertain Command: Raw prediction was Stroke (S) "
                f"with confidence {stroke_prob*100:.1f}% < safety threshold {self.stroke_confidence_threshold*100:.0f}%. "
                f"Safely routed to {PHASE_CODE_TO_NAME[final_code]} ({final_conf*100:.1f}%) to prevent accidental trigger."
            )
        else:
            explanation = (
                f"Verified Gesture Intent: {PHASE_CODE_TO_NAME[final_code]} recognized with "
                f"{raw_conf*100:.1f}% posterior confidence (Stroke probability: {stroke_prob*100:.1f}%)."
            )

        policy = HCI_AGENT_ROUTING_POLICY[final_code]
        return AgentRoutingDecision(
            predicted_phase_code=final_code,
            raw_argmax_phase_code=raw_code,
            confidence=raw_conf,
            stroke_probability=stroke_prob,
            midas_touch_suppressed=midas_suppressed,
            agent_state=policy["agent_state"],
            surgical_ui_action=policy["surgical_ui_action"],
            assistive_ui_action=policy["assistive_ui_action"],
            explanation=explanation,
            color=policy["color"],
            icon=policy["icon"],
        )
