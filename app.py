
import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
import sys
import os
from datetime import datetime

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from models.wafer_cnn import WaferCNN

st.set_page_config(
    page_title="The Invisible Defect | AI Lab",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# PREMIUM DASHBOARD DESIGN
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #071426 0%, #0A192B 55%, #0D2035 100%);
    color: #EAF2FA;
}

[data-testid="stSidebar"] {
    background: #09182A;
    border-right: 1px solid #1C354D;
}

[data-testid="stSidebar"] * {
    color: #DCEAF5;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

.hero {
    background: linear-gradient(110deg, #102A43, #0D2035);
    border: 1px solid #21445E;
    border-radius: 20px;
    padding: 30px;
    margin-bottom: 24px;
    box-shadow: 0 12px 35px rgba(0,0,0,0.22);
}

.hero-tag {
    color: #20D6C2;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero-title {
    color: #FFFFFF;
    font-size: 34px;
    font-weight: 800;
    margin: 10px 0 5px 0;
}

.hero-subtitle {
    color: #A9BED1;
    font-size: 15px;
}

.section-title {
    color: #FFFFFF;
    font-size: 22px;
    font-weight: 700;
    margin-top: 15px;
}

.metric-card {
    background: #10243B;
    border: 1px solid #24415B;
    border-radius: 15px;
    padding: 20px;
    min-height: 112px;
}

.metric-label {
    color: #A9BED1;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1px;
}

.metric-value {
    color: #20D6C2;
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

.info-card {
    background: #10243B;
    border: 1px solid #24415B;
    border-radius: 15px;
    padding: 20px;
}

.result-card {
    background: linear-gradient(135deg, #103A45, #10243B);
    border: 1px solid #20AFA5;
    border-radius: 16px;
    padding: 22px;
}

.result-label {
    color: #A9BED1;
    font-size: 12px;
    letter-spacing: 1px;
}

.result-value {
    color: #20D6C2;
    font-size: 30px;
    font-weight: 800;
    margin-top: 7px;
}

.small-muted {
    color: #9BB0C4;
    font-size: 13px;
}

div.stButton > button {
    background: linear-gradient(90deg, #20D6C2, #00A6FF);
    color: #071426;
    border: none;
    border-radius: 10px;
    font-weight: 800;
    min-height: 45px;
    width: 100%;
}

div.stButton > button:hover {
    color: #071426;
    border: 1px solid #FFFFFF;
    filter: brightness(1.08);
}

.stProgress > div > div > div > div {
    background-color: #20D6C2;
}

div[data-testid="stMetric"] {
    background: #10243B;
    border: 1px solid #24415B;
    border-radius: 12px;
    padding: 15px;
}

div[data-testid="stMetric"] label {
    color: #A9BED1;
}

hr {
    border-color: #24415B;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_model():

    model_path = os.path.join(
        BASE_DIR, "models", "wafer_cnn_best.pth"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"CNN model file not found: {model_path}"
        )

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False
    )

    classes = checkpoint["classes"]

    model = WaferCNN(num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, classes


def predict_wafer(wafer, model, classes):

    tensor = torch.from_numpy(
        wafer.copy()
    ).float().unsqueeze(0).unsqueeze(0) / 2.0

    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    return (
        str(classes[predicted.item()]),
        float(confidence.item() * 100)
    )


# --------------------------------------------------
# SESSION HISTORY
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []


def save_history(source, prediction, confidence, actual=None):

    st.session_state.history.insert(0, {
        "Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        "Source": source,
        "Predicted Defect": prediction,
        "Confidence": f"{confidence:.2f}%",
        "Actual Defect": actual if actual else "Not provided"
    })


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🔬 THE INVISIBLE DEFECT")
    st.caption("AI SEMICONDUCTOR INTELLIGENCE")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "AI Prediction Lab",
            "Model Performance",
            "Prediction History",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### MODEL STATUS")
    st.success("CNN Model Loaded")

    st.markdown("""
    <div class="small-muted">
    Architecture: CNN<br>
    Input: 64 × 64<br>
    Image: Grayscale<br>
    Classes: 9<br>
    Framework: PyTorch
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.caption("THE INVISIBLE DEFECT | 2026")


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

try:
    model, classes = load_model()

except Exception as error:
    st.error(f"Unable to load CNN model: {error}")
    st.stop()


# --------------------------------------------------
# COMMON HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-tag">AI-POWERED SEMICONDUCTOR ANALYSIS</div>
    <div class="hero-title">THE INVISIBLE DEFECT</div>
    <div class="hero-subtitle">
        Intelligent wafer map classification and defect analysis platform
    </div>
</div>
""", unsafe_allow_html=True)


# ==================================================
# PAGE 1: OVERVIEW
# ==================================================

if page == "Overview":

    st.markdown(
        '<div class="section-title">System Overview</div>',
        unsafe_allow_html=True
    )

    st.caption("Your semiconductor wafer intelligence at a glance.")

    cols = st.columns(4)

    metrics = [
        ("TEST ACCURACY", "94.97%"),
        ("DEFECT CLASSES", "09"),
        ("TEST SAMPLES", "25,943"),
        ("INPUT SIZE", "64 × 64")
    ]

    for col, (label, value) in zip(cols, metrics):

        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("")

    left, right = st.columns([1.3, 1])

    with left:

        st.markdown(
            '<div class="section-title">What This System Does</div>',
            unsafe_allow_html=True
        )

        st.markdown("""
        <div class="info-card">
            <h4 style="color:#20D6C2;">01 · Wafer Map Input</h4>
            <p class="small-muted">
            Accepts a dataset sample or a validated 64 × 64 PNG wafer map.
            </p>

            <h4 style="color:#20D6C2;">02 · CNN Analysis</h4>
            <p class="small-muted">
            Processes wafer patterns through the trained convolutional neural network.
            </p>

            <h4 style="color:#20D6C2;">03 · Defect Classification</h4>
            <p class="small-muted">
            Predicts one of nine wafer map categories and calculates model confidence.
            </p>

            <h4 style="color:#20D6C2;">04 · Result Visualization</h4>
            <p class="small-muted">
            Displays the predicted class, confidence and available evaluation results.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with right:

        st.markdown(
            '<div class="section-title">Supported Classes</div>',
            unsafe_allow_html=True
        )

        for i, defect in enumerate(classes, start=1):

            st.markdown(f"""
            <div style="
                background:#10243B;
                border:1px solid #24415B;
                border-radius:9px;
                padding:9px 13px;
                margin-bottom:7px;
                color:#DCEAF5;">
                <span style="color:#20D6C2;font-weight:800;">{i:02d}</span>
                &nbsp;&nbsp; {defect}
            </div>
            """, unsafe_allow_html=True)

    st.info(
        "Model evaluation accuracy: 94.97% on the independent "
        "WM-811K test dataset. Results on individual images may vary."
    )


# ==================================================
# PAGE 2: AI PREDICTION LAB
# ==================================================

elif page == "AI Prediction Lab":

    st.markdown(
        '<div class="section-title">AI Prediction Workspace</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Analyze wafer maps using the trained CNN classification model."
    )

    method = st.radio(
        "SELECT INPUT METHOD",
        ["Test Dataset Sample", "Upload Wafer Map Image"],
        horizontal=True
    )

    # ----------------------------------------------
    # DATASET SAMPLE
    # ----------------------------------------------

    if method == "Test Dataset Sample":

        data_path = os.path.join(
            BASE_DIR,
            "datasets",
            "processed",
            "wafer_split.npz"
        )

        # CLOUD DATASET AVAILABILITY CHECK

        if not os.path.exists(data_path):

            st.warning(
                "Test dataset is not available on the cloud server."
            )

            st.info(
                "Please select 'Upload Wafer Map Image' "
                "to test the trained CNN model."
            )

        else:

            try:

                data = np.load(data_path)

                X_test = data["X_test"]
                y_test = data["y_test"]

                if len(X_test) == 0:
                    st.warning("No test samples are available.")

                else:

                    st.markdown(
                        '<div class="info-card">',
                        unsafe_allow_html=True
                    )

                    st.write("**Dataset Sample Analysis**")

                    st.caption(
                        f"Available test samples: {len(X_test):,}"
                    )

                    index = st.number_input(
                        "Select wafer sample index",
                        min_value=0,
                        max_value=len(X_test) - 1,
                        value=0,
                        step=1
                    )

                    wafer = X_test[int(index)]

                    actual = str(
                        classes[int(y_test[int(index)])]
                    )

                    st.markdown("</div>", unsafe_allow_html=True)

                    if st.button(
                        "⚡ ANALYZE WAFER MAP",
                        type="primary"
                    ):

                        prediction, confidence = predict_wafer(
                            wafer, model, classes
                        )

                        save_history(
                            f"Dataset sample #{int(index)}",
                            prediction,
                            confidence,
                            actual
                        )

                        st.markdown("### Analysis Result")

                        image_col, result_col = st.columns([1, 1])

                        with image_col:

                            st.markdown("**INPUT WAFER MAP**")

                            fig, ax = plt.subplots(figsize=(5, 5))

                            fig.patch.set_facecolor("#10243B")
                            ax.set_facecolor("#10243B")

                            ax.imshow(
                                wafer,
                                cmap="viridis",
                                interpolation="nearest"
                            )

                            ax.axis("off")

                            st.pyplot(
                                fig,
                                use_container_width=True
                            )

                            plt.close(fig)

                        with result_col:

                            st.markdown("**CNN PREDICTION**")

                            st.markdown(f"""
                            <div class="result-card">
                                <div class="result-label">
                                PREDICTED DEFECT
                                </div>

                                <div class="result-value">
                                {prediction}
                                </div>

                                <br>

                                <div class="result-label">
                                MODEL CONFIDENCE
                                </div>

                                <div class="result-value">
                                {confidence:.2f}%
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                            st.progress(
                                min(max(confidence / 100, 0.0), 1.0)
                            )

                            st.write(
                                f"Actual class: **{actual}**"
                            )

                            if prediction == actual:
                                st.success(
                                    "✓ Prediction matches the actual label."
                                )
                            else:
                                st.warning(
                                    "Prediction does not match the actual label."
                                )

            except Exception as error:

                st.error(
                    f"Unable to load or analyze dataset: {error}"
                )

    # ----------------------------------------------
    # UPLOAD IMAGE
    # ----------------------------------------------

    else:

        st.markdown("""
        <div class="info-card">
            <h4 style="color:#20D6C2;">Upload Wafer Map</h4>

            <p class="small-muted">
            Upload a 64 × 64 grayscale PNG with original dataset
            pixel values 0, 1 and 2.
            </p>
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Choose wafer map PNG",
            type=["png"],
            key="wafer_upload"
        )

        if uploaded_file is not None:

            try:

                image = Image.open(uploaded_file).convert("L")

                image_col, info_col = st.columns([1, 1])

                with image_col:

                    st.markdown("**UPLOADED WAFER MAP**")

                    st.image(
                        image,
                        caption="Input wafer map",
                        width=300
                    )

                with info_col:

                    st.markdown("**IMAGE VALIDATION**")

                    if image.size != (64, 64):

                        st.error(
                            f"Invalid image size: {image.size}. "
                            "Required: 64 × 64 pixels."
                        )

                    else:

                        wafer = np.array(image)

                        unique_values = np.unique(wafer)

                        if not np.isin(
                            unique_values, [0, 1, 2]
                        ).all():

                            st.error(
                                "Invalid pixel encoding. "
                                "Only pixel values 0, 1 and 2 are accepted."
                            )

                        else:

                            st.success(
                                "Image validation successful!"
                            )

                            st.write("Image dimensions: **64 × 64**")
                            st.write("Pixel encoding: **Valid**")

                            if st.button(
                                "⚡ PREDICT UPLOADED WAFER",
                                type="primary"
                            ):

                                prediction, confidence = predict_wafer(
                                    wafer, model, classes
                                )

                                save_history(
                                    uploaded_file.name,
                                    prediction,
                                    confidence
                                )

                                st.markdown("### Prediction Result")

                                st.markdown(f"""
                                <div class="result-card">
                                    <div class="result-label">
                                    DETECTED WAFER CLASS
                                    </div>

                                    <div class="result-value">
                                    {prediction}
                                    </div>

                                    <br>

                                    <div class="result-label">
                                    MODEL CONFIDENCE
                                    </div>

                                    <div class="result-value">
                                    {confidence:.2f}%
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)

                                st.progress(
                                    min(max(confidence / 100, 0.0), 1.0)
                                )

                                st.success(
                                    "Prediction completed successfully!"
                                )

            except Exception as error:

                st.error(
                    f"Unable to process image: {error}"
                )


# ==================================================
# PAGE 3: MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.markdown(
        '<div class="section-title">Model Performance Analytics</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Evaluation results from the trained CNN model."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Test Accuracy", "94.97%")
    col2.metric("Macro F1-Score", "0.80")
    col3.metric("Weighted F1-Score", "0.95")

    st.markdown("### Classification Report")

    report = pd.DataFrame({
        "Defect Class": [
            "Center",
            "Donut",
            "Edge-Loc",
            "Edge-Ring",
            "Loc",
            "Near-full",
            "Random",
            "Scratch",
            "none"
        ],

        "Precision": [
            0.80, 0.80, 0.66, 0.95, 0.58,
            0.91, 0.74, 0.31, 0.99
        ],

        "Recall": [
            0.98, 0.84, 0.86, 0.98, 0.68,
            0.95, 0.85, 0.69, 0.96
        ],

        "F1-Score": [
            0.88, 0.82, 0.75, 0.96, 0.62,
            0.93, 0.79, 0.43, 0.98
        ],
    })

    st.dataframe(
        report,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Class-wise F1-Score")

    chart_data = report.set_index(
        "Defect Class"
    )[["F1-Score"]]

    st.bar_chart(
        chart_data,
        y="F1-Score"
    )

    confusion_path = os.path.join(
        BASE_DIR,
        "models",
        "confusion_matrix.png"
    )

    st.markdown("### Confusion Matrix")

    if os.path.exists(confusion_path):

        st.image(
            confusion_path,
            caption="CNN model confusion matrix",
            use_container_width=True
        )

    else:

        st.warning(
            "Confusion matrix image not found in the models folder."
        )

    st.info(
        "The dataset is class-imbalanced. The majority class "
        "'none' has more samples than several defect classes. "
        "Accuracy should therefore be considered together with "
        "precision, recall and F1-score."
    )


# ==================================================
# PAGE 4: PREDICTION HISTORY
# ==================================================

elif page == "Prediction History":

    st.markdown(
        '<div class="section-title">Prediction History</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Predictions performed during the current dashboard session."
    )

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.metric(
            "Total Predictions This Session",
            len(st.session_state.history)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇ Download Prediction History",
            data=csv_data,
            file_name="wafer_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):

            st.session_state.history = []
            st.rerun()

    else:

        st.info(
            "No predictions recorded yet. "
            "Visit the AI Prediction Lab to analyze a wafer map."
        )


# ==================================================
# PAGE 5: ABOUT PROJECT
# ==================================================

elif page == "About Project":

    st.markdown(
        '<div class="section-title">About The Invisible Defect</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">

        <h3 style="color:#20D6C2;">
        AI-Powered Semiconductor Wafer Defect Detection
        </h3>

        <p class="small-muted">
        The Invisible Defect is a deep-learning-based wafer map
        classification system designed to identify semiconductor
        manufacturing defect patterns using a Convolutional Neural Network.
        </p>

        <h4 style="color:#20D6C2;">Technology Stack</h4>

        <p class="small-muted">
        Python · PyTorch · CNN · NumPy · Matplotlib · Streamlit
        </p>

        <h4 style="color:#20D6C2;">Dataset</h4>

        <p class="small-muted">
        WM-811K wafer map dataset
        </p>

        <h4 style="color:#20D6C2;">Model Configuration</h4>

        <p class="small-muted">
        Input dimensions: 64 × 64<br>
        Image type: Grayscale<br>
        Output categories: 9<br>
        Evaluation accuracy: 94.97%
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.markdown("")

    st.success(
        "THE INVISIBLE DEFECT | Detecting hidden wafer patterns through AI."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown("""
<div style="text-align:center; padding:12px;">

    <div style="color:#20D6C2;font-weight:800;letter-spacing:2px;">
    THE INVISIBLE DEFECT
    </div>

    <div style="color:#8299AD;font-size:12px;margin-top:6px;">
    CNN-BASED SEMICONDUCTOR WAFER MAP CLASSIFICATION
    </div>

    <div style="color:#536B80;font-size:11px;margin-top:5px;">
    AI • DEEP LEARNING • DEFECT INTELLIGENCE
    </div>

</div>
""", unsafe_allow_html=True)
