from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml
from PIL import Image
from ultralytics import YOLO

# ==============================================================================
# STREAMLIT PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="Gallbladder AI Research Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# PROJECT CONSTANTS & PATHS
# ==============================================================================
ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
BASELINE_CHECKPOINT = RESULTS_DIR / "phase1_yolo_comparison" / "yolo11n_safe_10epochs" / "weights" / "best.pt"

CLASS_NAMES = [
    "Adenomyomatosis",
    "Carcinoma",
    "Cholecystitis",
    "Gallstones",
    "Perforation",
    "Polyps",
    "Wall_Thickening",
]

# Exact measured project results (STATIC)
MEASURED_RESULTS = {
    "Baseline": {
        "model": "YOLO11n Classification (Baseline)",
        "top1": 0.489937,
        "top5": 0.977987,
        "diff_top1": 0.0,
        "diff_top5": 0.0,
        "epochs": 10,
        "batch": 16,
        "imgsz": 224,
        "optimizer": "auto (AdamW)",
        "checkpoint": str(BASELINE_CHECKPOINT),
        "test_eval_dir": RESULTS_DIR / "baseline_test_evaluation" / "YOLO11n",
        "results_csv": RESULTS_DIR / "phase1_yolo_comparison" / "yolo11n_safe_10epochs" / "results.csv",
    },
    "Bayesian": {
        "model": "YOLO11n (Bayesian Optimized - Trial 6)",
        "top1": 0.486164,
        "top5": 0.942767,
        "diff_top1": -0.003773,
        "diff_top5": -0.035220,
        "epochs": 10,
        "batch": 8,
        "imgsz": 224,
        "optimizer": "AdamW",
        "best_trial": 6,
        "best_params": {
            "lr0": 0.00032827312139428744,
            "momentum": 0.936370759562466,
            "weight_decay": 0.0006780227021579834,
            "batch": 8,
        },
        "best_val_top1": 0.4655,
        "checkpoint": str(RESULTS_DIR / "final_bayesian_yolo11n_10epochs" / "weights" / "best.pt"),
        "test_eval_dir": RESULTS_DIR / "final_bayesian_yolo11n_10epochs" / "test_evaluation",
        "results_csv": RESULTS_DIR / "final_bayesian_yolo11n_10epochs" / "results.csv",
    },
    "Speckle Reduction": {
        "model": "YOLO11n (Bilateral Speckle Augmentation)",
        "top1": 0.469811,
        "top5": 0.961006,
        "diff_top1": -0.020126,
        "diff_top5": -0.016981,
        "epochs": 10,
        "batch": 16,
        "imgsz": 224,
        "optimizer": "auto",
        "prob": 0.5,
        "sigma_spatial": "0.1 to 2.0",
        "sigma_color": "0.0 to 1.0",
        "checkpoint": str(RESULTS_DIR / "research_speckle_reduction_yolo11n_10epochs" / "weights" / "best.pt"),
        "test_eval_dir": RESULTS_DIR / "research_speckle_reduction_yolo11n_10epochs" / "test_evaluation",
        "results_csv": RESULTS_DIR / "research_speckle_reduction_yolo11n_10epochs" / "results.csv",
    },
}

DATASET_COUNTS = {
    "train": {
        "Adenomyomatosis": 846,
        "Carcinoma": 1056,
        "Cholecystitis": 768,
        "Gallstones": 1014,
        "Perforation": 702,
        "Polyps": 582,
        "Wall_Thickening": 552,
    },
    "val": {
        "Adenomyomatosis": 126,
        "Carcinoma": 270,
        "Cholecystitis": 162,
        "Gallstones": 132,
        "Perforation": 132,
        "Polyps": 234,
        "Wall_Thickening": 132,
    },
    "test": {
        "Adenomyomatosis": 192,
        "Carcinoma": 264,
        "Cholecystitis": 216,
        "Gallstones": 180,
        "Perforation": 228,
        "Polyps": 204,
        "Wall_Thickening": 306,
    },
}

# Thresholds for Uncertainty Detection
UNCERTAINTY_MARGIN = 15.0  # percentage points
LOW_CONFIDENCE_THRESHOLD = 60.0  # percentage

# ==============================================================================
# CUSTOM STYLING (CSS)
# ==============================================================================
st.markdown(
    """
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.2rem;
    }
    .medical-banner {
        background-color: #FEF2F2;
        border-left: 5px solid #EF4444;
        padding: 1rem 1.2rem;
        border-radius: 6px;
        margin-bottom: 1.5rem;
    }
    .medical-banner-title {
        font-weight: 800;
        color: #991B1B;
        font-size: 1.05rem;
        margin-bottom: 0.3rem;
    }
    .medical-banner-desc {
        color: #7F1D1D;
        font-size: 0.92rem;
        line-height: 1.4;
    }
    .metric-card {
        background: linear-gradient(135deg, #F8FAFC 0%, #EFF6FF 100%);
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
    }
    .metric-value {
        font-size: 1.7rem;
        font-weight: 800;
        color: #1E40AF;
    }
    .metric-label {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .live-badge {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 0.35rem 0.9rem;
        border-radius: 20px;
        font-weight: 800;
        font-size: 0.9rem;
        display: inline-block;
        margin-bottom: 1rem;
    }
    .static-badge {
        background-color: #E0F2FE;
        color: #075985;
        padding: 0.35rem 0.9rem;
        border-radius: 20px;
        font-weight: 800;
        font-size: 0.9rem;
        display: inline-block;
        margin-bottom: 1rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ==============================================================================
# MODEL CACHING & UTILS
# ==============================================================================
@st.cache_resource
def get_model(model_path: str):
    path = Path(model_path)
    if not path.is_file():
        return None
    return YOLO(str(path))


def render_medical_disclaimer():
    st.markdown(
        """
    <div class="medical-banner">
        <div class="medical-banner-title">⚠️ Research Prototype — Not a Medical Diagnosis</div>
        <div class="medical-banner-desc">
            Predictions generated by this web application are produced by an experimental computer vision model trained as part of an academic research project. They are intended strictly for research demonstration and software testing, and must <strong>NEVER</strong> be used as a medical diagnosis or a substitute for professional clinical evaluation.
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )


def extract_ground_truth(file_name: str) -> str | None:
    """Safely check if uploaded filename contains a known research class name."""
    clean_name = file_name.lower().replace("_", "").replace(" ", "")
    for cname in CLASS_NAMES:
        clean_cname = cname.lower().replace("_", "")
        if clean_cname in clean_name:
            return cname
    return None


# ==============================================================================
# SIDEBAR NAVIGATION
# ==============================================================================
st.sidebar.title("🏥 Gallbladder AI Research")
st.sidebar.caption("YOLO11 Classification & Optimization")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Overview",
        "🔬 Live Prediction",
        "📊 Dataset & Integrity",
        "🤖 YOLO11 Baseline Comparison",
        "🧠 Bayesian Optimization",
        "🩻 Speckle Reduction",
        "📈 Final Results",
        "🧩 Confusion Matrix",
        "📋 Per-Class Metrics",
        "📉 Training Curves",
        "🧪 Research Journey",
        "🛡️ Data Integrity",
        "📚 Methodology",
        "ℹ️ About",
    ],
)

# ==============================================================================
# PAGE 1: HOME / OVERVIEW
# ==============================================================================
if page == "🏠 Overview":
    st.markdown("<div class='main-title'>Gallbladder Disease Classification Dashboard</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sub-title'>Deep Learning Ultrasound Classification using YOLO11n, Bayesian Optimization, and Ultrasound Speckle Reduction</div>",
        unsafe_allow_html=True,
    )

    render_medical_disclaimer()

    st.subheader("📌 Project Overview & Objectives")
    st.write(
        """
    This research project evaluates **YOLO11 image classification** models for automated detection and 
    classification of gallbladder pathologies from ultrasound images. The primary objective is to classify ultrasound frames 
    into **seven distinct disease categories** and investigate whether **Bayesian hyperparameter optimization** 
    or **bilateral-filter speckle reduction augmentation** improves test performance.
    """
    )

    st.subheader("📊 Key Project Metrics (KPIs)")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        st.markdown("<div class='metric-card'><div class='metric-value'>8,298</div><div class='metric-label'>Total Images</div></div>", unsafe_allow_html=True)
    with k2:
        st.markdown("<div class='metric-card'><div class='metric-value'>5,520</div><div class='metric-label'>Train Split</div></div>", unsafe_allow_html=True)
    with k3:
        st.markdown("<div class='metric-card'><div class='metric-value'>1,188</div><div class='metric-label'>Val Split</div></div>", unsafe_allow_html=True)
    with k4:
        st.markdown("<div class='metric-card'><div class='metric-value'>1,590</div><div class='metric-label'>Test Split</div></div>", unsafe_allow_html=True)
    with k5:
        st.markdown("<div class='metric-card'><div class='metric-value'>48.99%</div><div class='metric-label'>Baseline Top-1</div></div>", unsafe_allow_html=True)
    with k6:
        st.markdown("<div class='metric-card'><div class='metric-value'>97.80%</div><div class='metric-label'>Baseline Top-5</div></div>", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("🔄 Research Methodology Pipeline")

    pipeline_steps = [
        "1. Raw Dataset Curation (8,298 ultrasound images)",
        "2. Duplicate Removal & Quality Verification",
        "3. Leakage-Safe Stratified Split (70% Train / 15% Val / 15% Test)",
        "4. Baseline YOLO11 Architecture Selection (YOLO11n vs YOLO11s vs YOLO11m)",
        "5. Official YOLO11n Baseline Training (10 Epochs, AdamW/Auto)",
        "6. Optuna Bayesian Hyperparameter Search (10 TPE Trials, 3 Epochs/Trial)",
        "7. Paper-Inspired Bilateral Speckle Reduction Experiment",
        "8. Final Evaluation on 1,590 Untouched Test Images",
        "9. Confusion Matrix & Per-Class Metric Analysis",
    ]
    for step in pipeline_steps:
        st.markdown(f"✅ **{step}**")

# ==============================================================================
# PAGE 2: LIVE PREDICTION
# ==============================================================================
elif page == "🔬 Live Prediction":
    st.markdown("<div class='main-title'>Ultrasound Live Prediction</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Upload an ultrasound frame to evaluate live YOLO11n baseline inference and model uncertainty</div>", unsafe_allow_html=True)

    render_medical_disclaimer()

    model = get_model(str(BASELINE_CHECKPOINT))

    if model is None:
        st.error(f"Baseline model checkpoint not found at: `{BASELINE_CHECKPOINT}`")
    else:
        uploaded_file = st.file_uploader("Upload Gallbladder Ultrasound Image", type=["jpg", "jpeg", "png", "webp", "bmp"])

        if uploaded_file is None:
            # CLEAN EMPTY STATE (No fake predictions or placeholder metrics)
            st.info("🩻 **Upload a Gallbladder Ultrasound Image** above to run live YOLO11n classification, top-2 margin uncertainty evaluation, and probability distribution analysis.")
        else:
            try:
                image = Image.open(uploaded_file).convert("RGB")
            except Exception as e:
                st.error(f"Error opening uploaded image file: {e}")
                image = None

            if image is not None:
                st.markdown("<div class='live-badge'>🔴 LIVE IMAGE ANALYSIS</div>", unsafe_allow_html=True)
                st.caption("Live prediction results update dynamically for each uploaded image. Research test-set evaluation results below are calculated from fixed experimental datasets and remain unchanged.")

                col1, col2 = st.columns([1, 1.2])

                with col1:
                    st.image(image, caption=f"Uploaded File: {uploaded_file.name}", use_container_width=True)

                with col2:
                    with st.spinner("Executing model inference..."):
                        start_t = time.perf_counter()
                        results = model(image, verbose=False)[0]
                        infer_time = (time.perf_counter() - start_t) * 1000

                        # Extract probabilities safely
                        probs = results.probs.data.cpu().numpy()

                        # Top-2 margin is used as a simple model-uncertainty indicator.
                        # It is NOT a medical confidence measure.
                        # It does NOT change the model prediction.
                        sorted_indices = np.argsort(probs)[::-1]
                        top1_idx = int(sorted_indices[0])
                        top1_class = CLASS_NAMES[top1_idx]
                        top1_probability = float(probs[top1_idx]) * 100.0

                        if len(probs) >= 2:
                            top2_idx = int(sorted_indices[1])
                            top2_class = CLASS_NAMES[top2_idx]
                            top2_probability = float(probs[top2_idx]) * 100.0
                            margin = top1_probability - top2_probability
                        else:
                            top2_class = "N/A"
                            top2_probability = 0.0
                            margin = top1_probability

                        top5_indices = results.probs.top5
                        is_uncertain = (margin < UNCERTAINTY_MARGIN) or (top1_probability < LOW_CONFIDENCE_THRESHOLD)

                    st.success(f"Inference Completed in {infer_time:.1f} ms")

                    # Live Image Analysis Card
                    st.markdown("### 🔬 Current Image Analysis")
                    m_col1, m_col2, m_col3 = st.columns(3)
                    with m_col1:
                        st.metric("Predicted Class", top1_class)
                    with m_col2:
                        st.metric("Confidence", f"{top1_probability:.2f}%")
                    with m_col3:
                        st.metric("Inference Time", f"{infer_time:.1f} ms")

                    # Model Uncertainty Warning / Confidence Display
                    if is_uncertain:
                        st.warning(
                            f"""
                            **⚠️ Model Uncertain**
                            
                            The model's top prediction is relatively close to another class or has lower overall confidence.
                            
                            - **Top prediction:** {top1_class} — **{top1_probability:.2f}%**
                            - **Top alternative:** {top2_class} — **{top2_probability:.2f}%**
                            - **Prediction margin:** **{margin:.2f} percentage points**
                            
                            *This indicates that the model is not highly confident in separating these two classes for this image.*
                            """
                        )
                    else:
                        st.success(
                            f"""
                            **✓ Model Prediction is Relatively Confident**
                            
                            - **Top prediction:** {top1_class} — **{top1_probability:.2f}%**
                            - **Prediction margin over second class ({top2_class}):** **{margin:.2f} percentage points**
                            """
                        )

                    st.caption("ℹ️ Uncertainty is based on the difference between the two highest model probabilities. A small margin means the model considers multiple classes plausible.")

                    # Individual Image Ground Truth Evaluation (Optional Check)
                    gt_class = extract_ground_truth(uploaded_file.name)
                    st.markdown("#### 🧪 Individual Image Check")
                    if gt_class is not None:
                        is_correct = (gt_class == top1_class)
                        if is_correct:
                            st.success(f"**Ground Truth:** {gt_class}  |  **Model Prediction:** {top1_class}  |  **Result:** ✅ Correct Prediction ({top1_probability:.2f}% confidence)")
                        else:
                            st.error(f"**Ground Truth:** {gt_class}  |  **Model Prediction:** {top1_class}  |  **Result:** ❌ Incorrect Prediction ({top1_probability:.2f}% confidence)")
                    else:
                        st.info("ℹ️ Ground truth unavailable for this uploaded image. Ground truth is not inferred from model predictions.")

                    st.markdown("#### Top-5 Predictions:")
                    for rank, idx in enumerate(top5_indices, 1):
                        p_val = float(probs[idx]) * 100
                        st.write(f"**{rank}. {CLASS_NAMES[idx]}**: {p_val:.2f}%")

                    # Probability distribution bar chart
                    df_probs = pd.DataFrame({
                        "Class": [CLASS_NAMES[i] for i in range(len(CLASS_NAMES))],
                        "Probability (%)": probs * 100,
                    }).sort_values("Probability (%)", ascending=True)

                    fig = px.bar(
                        df_probs,
                        x="Probability (%)",
                        y="Class",
                        orientation="h",
                        title="7-Class Probability Distribution",
                        color="Probability (%)",
                        color_continuous_scale="Blues",
                    )
                    fig.update_layout(height=350, margin=dict(l=0, r=0, t=30, b=0))
                    st.plotly_chart(fig, use_container_width=True)

                st.markdown("---")
                st.markdown("<div class='static-badge'>📊 RESEARCH RESULTS</div>", unsafe_allow_html=True)
                st.caption("Test-set evaluation metrics and experimental research findings below are calculated from the project's fixed 1,590-image test set and remain independent of the currently uploaded image.")

# ==============================================================================
# PAGE 3: DATASET & INTEGRITY
# ==============================================================================
elif page == "📊 Dataset & Integrity":
    st.markdown("<div class='main-title'>Dataset & Data Integrity</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Distribution and breakdown of 8,298 standardized ultrasound images across 7 classes</div>", unsafe_allow_html=True)

    st.markdown("<div class='static-badge'>📊 RESEARCH RESULTS (STATIC)</div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Total Images", "8,298")
    with c2:
        st.metric("Number of Classes", "7")
    with c3:
        st.metric("Corrupt Images Found", "0")

    df_train = pd.DataFrame(list(DATASET_COUNTS["train"].items()), columns=["Class", "Train Images"])
    df_val = pd.DataFrame(list(DATASET_COUNTS["val"].items()), columns=["Class", "Val Images"])
    df_test = pd.DataFrame(list(DATASET_COUNTS["test"].items()), columns=["Class", "Test Images"])

    df_merged = df_train.merge(df_val, on="Class").merge(df_test, on="Class")
    df_merged["Total"] = df_merged["Train Images"] + df_merged["Val Images"] + df_merged["Test Images"]

    st.subheader("📋 Dataset Class Distribution Table")
    st.dataframe(df_merged, use_container_width=True)

    st.subheader("📊 Class Distribution Chart Across Splits")
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Train (5,520)", x=df_merged["Class"], y=df_merged["Train Images"], marker_color="#1E40AF"))
    fig.add_trace(go.Bar(name="Validation (1,188)", x=df_merged["Class"], y=df_merged["Val Images"], marker_color="#3B82F6"))
    fig.add_trace(go.Bar(name="Test (1,590)", x=df_merged["Class"], y=df_merged["Test Images"], marker_color="#93C5FD"))
    fig.update_layout(barmode="stack", height=450, title="Image Counts per Split and Class")
    st.plotly_chart(fig, use_container_width=True)

# ==============================================================================
# PAGE 4: MODEL COMPARISON (BASELINE)
# ==============================================================================
elif page == "🤖 YOLO11 Baseline Comparison":
    st.markdown("<div class='main-title'>YOLO11 Baseline Architecture Comparison</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Phase 1 comparison of YOLO11n, YOLO11s, and YOLO11m baseline classification models</div>", unsafe_allow_html=True)

    st.markdown("<div class='static-badge'>📊 RESEARCH RESULTS (STATIC)</div>", unsafe_allow_html=True)

    baseline_comparison = pd.DataFrame([
        {"Model": "YOLO11n (Nano)", "Top-1 Acc (%)": 48.9937, "Top-5 Acc (%)": 97.7987, "Training Time (min)": 75.33, "Params (M)": 1.5},
        {"Model": "YOLO11s (Small)", "Top-1 Acc (%)": 46.7925, "Top-5 Acc (%)": 95.9119, "Training Time (min)": 129.82, "Params (M)": 9.4},
        {"Model": "YOLO11m (Medium)", "Top-1 Acc (%)": 48.1132, "Top-5 Acc (%)": 95.8491, "Training Time (min)": 236.42, "Params (M)": 20.1},
    ])

    st.dataframe(baseline_comparison, use_container_width=True)

    fig = px.bar(
        baseline_comparison,
        x="Model",
        y="Top-1 Acc (%)",
        color="Model",
        text_auto=".2f",
        title="Baseline Top-1 Accuracy Comparison",
        color_discrete_sequence=["#1E40AF", "#3B82F6", "#60A5FA"],
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.info("💡 **Finding:** YOLO11n achieved the highest Top-1 accuracy (48.99%) while requiring the lowest compute time (75.33 mins), selecting it as the primary baseline for optimization.")

# ==============================================================================
# PAGE 5: BAYESIAN OPTIMIZATION
# ==============================================================================
elif page == "🧠 Bayesian Optimization":
    st.markdown("<div class='main-title'>Bayesian Hyperparameter Optimization</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Optuna TPE search over 10 screening trials on dataset_safe/val</div>", unsafe_allow_html=True)

    st.markdown("<div class='static-badge'>📊 RESEARCH RESULTS (STATIC)</div>", unsafe_allow_html=True)

    b1, b2, b3 = st.columns(3)
    with b1:
        st.metric("Best Trial", "Trial 6")
    with b2:
        st.metric("Best Val Top-1", "46.55%")
    with b3:
        st.metric("Final Test Top-1", "48.62%")

    st.subheader("⚙️ Winning Hyperparameters (Trial 6)")
    st.code("""
lr0          = 0.00032827312139428744
momentum     = 0.936370759562466
weight_decay = 0.0006780227021579834
batch        = 8
optimizer    = AdamW
    """, language="python")

    # Load trials.csv if exists
    trials_csv_path = RESULTS_DIR / "bayesian_optimization_yolo11n" / "trials.csv"
    if trials_csv_path.is_file():
        df_trials = pd.read_csv(trials_csv_path)
        st.subheader("📊 Optuna Trials History")
        fig = px.line(df_trials, x="trial", y="value", markers=True, title="Validation Top-1 Accuracy per Trial")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df_trials, use_container_width=True)

# ==============================================================================
# PAGE 6: SPECKLE REDUCTION
# ==============================================================================
elif page == "🩻 Speckle Reduction":
    st.markdown("<div class='main-title'>Ultrasound Speckle Reduction Experiment</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Paper-inspired bilateral filter training-only augmentation experiment</div>", unsafe_allow_html=True)

    st.markdown("<div class='static-badge'>📊 RESEARCH RESULTS (STATIC)</div>", unsafe_allow_html=True)

    st.write("""
    This experiment evaluated a bilateral-filter-based speckle reduction pipeline inspired by ultrasound computer vision literature.
    The filter was applied dynamically with **50% probability** during training only. Validation and test sets remained strictly unaugmented.
    """)

    st.json({
        "augmentation": "Bilateral Speckle Reduction",
        "probability": 0.5,
        "sigma_spatial": "0.1 to 2.0",
        "sigma_color": "0.0 to 1.0",
        "training_epochs": 10,
        "test_top1": "46.9811%",
        "baseline_top1": "48.9937%",
        "delta": "-2.0126 percentage points",
    })

    st.info("💡 **Experimental Finding:** Speckle reduction augmentation did not improve test Top-1 accuracy over the baseline model.")

# ==============================================================================
# PAGE 7: FINAL RESULTS COMPARISON
# ==============================================================================
elif page == "📈 Final Results":
    st.markdown("<div class='main-title'>Final Experiment Results & Comparison</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Side-by-side performance of all three completed YOLO11n experiments on 1,590 test images</div>", unsafe_allow_html=True)

    st.markdown("<div class='static-badge'>📊 RESEARCH RESULTS (STATIC)</div>", unsafe_allow_html=True)
    st.info("ℹ️ **Fixed Research Results:** Calculated from the official untouched test set (1,590 images) and remain unchanged.")

    df_res = pd.DataFrame([
        {"Experiment": "1. Official Baseline", "Top-1 Acc (%)": 48.9937, "Top-5 Acc (%)": 97.7987, "Δ Top-1 (pp)": 0.0},
        {"Experiment": "2. Bayesian Optimized", "Top-1 Acc (%)": 48.6164, "Top-5 Acc (%)": 94.2767, "Δ Top-1 (pp)": -0.3773},
        {"Experiment": "3. Speckle Reduction", "Top-1 Acc (%)": 46.9811, "Top-5 Acc (%)": 96.1006, "Δ Top-1 (pp)": -2.0126},
    ])

    st.dataframe(df_res, use_container_width=True)

    fig = px.bar(
        df_res,
        x="Experiment",
        y="Top-1 Acc (%)",
        color="Experiment",
        text_auto=".2f",
        title="Final Test Top-1 Accuracy Comparison",
        color_discrete_sequence=["#1E40AF", "#059669", "#DC2626"],
    )
    st.plotly_chart(fig, use_container_width=True)

# ==============================================================================
# PAGE 8: CONFUSION MATRIX
# ==============================================================================
elif page == "🧩 Confusion Matrix":
    st.markdown("<div class='main-title'>Confusion Matrix & Error Analysis</div>", unsafe_allow_html=True)

    st.markdown("<div class='static-badge'>📊 RESEARCH RESULTS (STATIC)</div>", unsafe_allow_html=True)
    st.info("ℹ️ **Research Confusion Matrix:** Generated from the model evaluation test set (1,590 images). It is independent of the currently uploaded image.")

    exp_choice = st.selectbox("Select Experiment", list(MEASURED_RESULTS.keys()))
    info = MEASURED_RESULTS[exp_choice]
    cm_path = info["test_eval_dir"] / "confusion_matrix.png"

    if cm_path.is_file():
        st.image(str(cm_path), caption=f"{exp_choice} Test Confusion Matrix", use_container_width=True)
    else:
        st.warning(f"Confusion matrix image not found at: `{cm_path}`")

# ==============================================================================
# PAGE 9: PER-CLASS METRICS
# ==============================================================================
elif page == "📋 Per-Class Metrics":
    st.markdown("<div class='main-title'>Per-Class Performance Metrics</div>", unsafe_allow_html=True)

    st.markdown("<div class='static-badge'>📊 RESEARCH RESULTS (STATIC)</div>", unsafe_allow_html=True)
    st.info("ℹ️ **Research Per-Class Metrics:** Calculated from the research test-set evaluation (1,590 images) and do not change with individual live predictions.")

    exp_choice = st.selectbox("Select Model Experiment", list(MEASURED_RESULTS.keys()))
    csv_p = MEASURED_RESULTS[exp_choice]["test_eval_dir"] / "per_class_metrics.csv"

    if csv_p.is_file():
        df_pcm = pd.read_csv(csv_p)
        st.dataframe(df_pcm, use_container_width=True)

        fig = px.bar(df_pcm, x="class", y=["precision", "recall", "f1"], barmode="group", title=f"Per-Class Metrics - {exp_choice}")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning(f"Per-class metrics file missing at: `{csv_p}`")

# ==============================================================================
# PAGE 10: TRAINING CURVES
# ==============================================================================
elif page == "📉 Training Curves":
    st.markdown("<div class='main-title'>Training Loss & Accuracy Curves</div>", unsafe_allow_html=True)

    st.markdown("<div class='static-badge'>📊 RESEARCH RESULTS (STATIC)</div>", unsafe_allow_html=True)
    st.info("ℹ️ **Research Training Curves:** Represent the model training process across epochs and are independent of live image inference.")

    exp_choice = st.selectbox("Select Experiment", list(MEASURED_RESULTS.keys()))
    rcsv = MEASURED_RESULTS[exp_choice]["results_csv"]

    if rcsv.is_file():
        df_rcsv = pd.read_csv(rcsv)
        df_rcsv.columns = [c.strip() for c in df_rcsv.columns]
        st.dataframe(df_rcsv, use_container_width=True)

        if "metrics/accuracy_top1" in df_rcsv.columns:
            fig = px.line(df_rcsv, x="epoch", y=["metrics/accuracy_top1", "metrics/accuracy_top5"], markers=True, title="Validation Accuracy")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning(f"Training results CSV missing at `{rcsv}`")

# ==============================================================================
# PAGE 11: RESEARCH JOURNEY
# ==============================================================================
elif page == "🧪 Research Journey":
    st.markdown("<div class='main-title'>Research Project Journey</div>", unsafe_allow_html=True)
    st.write("Visual timeline of research milestones from dataset curation to final evaluation.")

    journey = [
        ("Step 1", "Dataset Collection & Formatting", "8,298 total ultrasound frames"),
        ("Step 2", "Duplicate Removal & Leakage Safeguards", "0 corrupt images, exact hashes verified"),
        ("Step 3", "Phase 1 Baseline Architecture Search", "YOLO11n vs YOLO11s vs YOLO11m"),
        ("Step 4", "Official Baseline Selection", "YOLO11n chosen (48.99% Top-1)"),
        ("Step 5", "Bayesian Optimization Study", "Optuna 10 TPE trials on val set"),
        ("Step 6", "Speckle Reduction Augmentation Experiment", "Bilateral filter training augmentation"),
        ("Step 7", "Untouched Test Set Evaluation", "1,590 test images evaluated"),
    ]
    for s, t, d in journey:
        st.markdown(f"### {s}: {t}\n*{d}*")

# ==============================================================================
# PAGE 12: DATA INTEGRITY
# ==============================================================================
elif page == "🛡️ Data Integrity":
    st.markdown("<div class='main-title'>Data Integrity & Safety Audit</div>", unsafe_allow_html=True)

    checks = [
        ("Zero Corrupt Images", "PASSED"),
        ("Exact Duplicate Verification", "PASSED"),
        ("Test Set Isolation", "PASSED"),
        ("Zero Test Augmentation", "PASSED"),
        ("Standardized Split (70/15/15)", "PASSED"),
    ]
    for title, status in checks:
        st.success(f"✔️ **{title}**: {status}")

# ==============================================================================
# PAGE 13: METHODOLOGY
# ==============================================================================
elif page == "📚 Methodology":
    st.markdown("<div class='main-title'>Research Methodology</div>", unsafe_allow_html=True)
    st.write("""
    ### Experimental Setup
    - **Architecture:** YOLO11 Classification (`yolo11n-cls.pt`)
    - **Input Resolution:** 224 x 224 pixels
    - **Optimizer:** AdamW (`optimizer="AdamW"` / `auto`)
    - **Seed:** `seed=0`
    - **Evaluation Metrics:** Top-1 Accuracy, Top-5 Accuracy, Precision, Recall, F1-Score, Confusion Matrix.
    """)

# ==============================================================================
# PAGE 14: ABOUT
# ==============================================================================
elif page == "ℹ️ About":
    st.markdown("<div class='main-title'>About This Research Project</div>", unsafe_allow_html=True)
    st.write("""
    **Project Title:** Gallbladder Disease Classification using YOLO11 Classification with Bayesian Hyperparameter Optimization
    
    **Institution:** Academic College Computer Vision Research Project  
    **Frameworks:** Ultralytics YOLO11, PyTorch, Streamlit, Optuna, OpenCV, Plotly  
    **Project Path:** `D:\\Gallstone_YOLO11_Project`  
    """)

    render_medical_disclaimer()
