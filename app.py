
import os
import sys
import hashlib
from datetime import datetime

import streamlit as st
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

# ==================================================
# PROJECT CONFIGURATION
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from models.wafer_cnn import WaferCNN

CLASSES_FALLBACK = [
    "Center", "Donut", "Edge-Loc", "Edge-Ring",
    "Loc", "Near-full", "Random", "Scratch", "none"
]

TARGET_SIZE = (64, 64)
MIN_INPUT_DIMENSION = 8
MAX_INPUT_DIMENSION = 4096

TEST_ACCURACY = "94.97%"
TEST_SAMPLES = "25,943"

st.set_page_config(
    page_title="The Invisible Defect | AI Lab",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# THEME
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(
        135deg, #071426 0%, #0A192B 55%, #0D2035 100%
    );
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

h1, h2, h3, h4 {
    color: #FFFFFF !important;
}

p, label, li {
    color: #DCEAF5;
}

div[data-testid="stMetric"] {
    background: #10243B;
    border: 1px solid #24415B;
    border-radius: 14px;
    padding: 18px;
}

div[data-testid="stMetric"] label {
    color: #A9BED1 !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #20D6C2 !important;
}

div.stButton > button {
    background: linear-gradient(90deg, #00A6FF, #20D6C2);
    color: #071426;
    border: none;
    border-radius: 10px;
    font-weight: 800;
    min-height: 45px;
    width: 100%;
}

div.stButton > button:hover {
    filter: brightness(1.1);
    color: #071426;
}

.stProgress > div > div > div > div {
    background-color: #20D6C2;
}

hr {
    border-color: #24415B;
}

[data-testid="stFileUploader"] {
    background: #10243B;
    border: 1px dashed #20D6C2;
    border-radius: 12px;
    padding: 15px;
}

div[data-testid="stRadio"] label {
    color: #DCEAF5;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# MODEL LOADING
# ==================================================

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

    classes = list(
        checkpoint.get("classes", CLASSES_FALLBACK)
    )

    if len(classes) != 9:
        raise ValueError(
            f"Expected 9 classes, found {len(classes)}."
        )

    model = WaferCNN(num_classes=9)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, classes


# ==================================================
# PREPROCESSING
# ==================================================

def preprocess_wafer_array(wafer):

    wafer = np.asarray(wafer)

    # Accept H x W, H x W x 1, or 1 x H x W

    if wafer.ndim == 3:

        if wafer.shape[-1] == 1:
            wafer = wafer[:, :, 0]

        elif wafer.shape[0] == 1:
            wafer = wafer[0]

        else:
            raise ValueError(
                "Only single-channel grayscale wafer maps are accepted."
            )

    if wafer.ndim != 2:
        raise ValueError(
            "Invalid input. Expected a 2D grayscale wafer map."
        )

    height, width = wafer.shape

    if not (
        MIN_INPUT_DIMENSION <= height <= MAX_INPUT_DIMENSION
        and MIN_INPUT_DIMENSION <= width <= MAX_INPUT_DIMENSION
    ):
        raise ValueError(
            f"Invalid image dimensions: {height} x {width}. "
            f"Allowed dimensions: {MIN_INPUT_DIMENSION} to "
            f"{MAX_INPUT_DIMENSION} pixels."
        )

    if not np.issubdtype(wafer.dtype, np.number):
        raise ValueError("Image contains non-numeric values.")

    if not np.isfinite(wafer).all():
        raise ValueError("Image contains invalid pixel values.")

    if not np.isin(wafer, [0, 1, 2]).all():
        raise ValueError(
            "Invalid pixel encoding. Only values 0, 1 and 2 are accepted."
        )

    encoded = wafer.astype(np.uint8)

    if not np.any(encoded):
        raise ValueError(
            "The uploaded wafer map is empty."
        )

    # Nearest-neighbor preserves categorical pixel values.

    image = Image.fromarray(encoded)

    image = image.resize(
        TARGET_SIZE,
        Image.Resampling.NEAREST
    )

    processed = np.asarray(
        image,
        dtype=np.uint8
    )

    if not np.isin(processed, [0, 1, 2]).all():
        raise ValueError(
            "Preprocessing produced invalid pixel values."
        )

    return processed


def load_encoded_wafer_png(uploaded_file):

    uploaded_file.seek(0)

    image = Image.open(uploaded_file)

    if image.format != "PNG":
        raise ValueError("Only PNG files are accepted.")

    if image.mode not in ("L", "I", "I;16", "I;16L", "I;16B"):
        raise ValueError(
            "Only single-channel grayscale categorical PNG images "
            "are accepted. RGB/RGBA photos are not supported."
        )

    original_size = image.size

    array = np.asarray(image)

    processed = preprocess_wafer_array(array)

    return processed, original_size


# ==================================================
# PREDICTION
# ==================================================

def predict_wafer(wafer, model, classes):

    wafer = np.asarray(wafer)

    if wafer.shape != TARGET_SIZE:
        raise ValueError(
            "Prediction input must already be preprocessed to 64 x 64."
        )

    if not np.isin(wafer, [0, 1, 2]).all():
        raise ValueError(
            "Prediction input contains invalid pixel values."
        )

    tensor = torch.from_numpy(
        wafer.astype(np.float32).copy()
    ).unsqueeze(0).unsqueeze(0)

    tensor = tensor / 2.0

    with torch.inference_mode():

        output = model(tensor)

        if output.shape != (1, len(classes)):
            raise ValueError(
                "CNN output shape does not match the class count."
            )

        probabilities = torch.softmax(output, dim=1)

        confidence, predicted = torch.max(
            probabilities, dim=1
        )

    probability_values = probabilities[0].cpu().numpy()

    class_probabilities = {
        classes[i]: float(probability_values[i] * 100)
        for i in range(len(classes))
    }

    prediction = classes[predicted.item()]

    confidence_value = float(confidence.item() * 100)

    return (
        prediction,
        confidence_value,
        class_probabilities
    )


# ==================================================
# SESSION STATE
# ==================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "active_input_id" not in st.session_state:
    st.session_state.active_input_id = None


def save_history(
    source,
    prediction,
    confidence,
    actual=None
):

    st.session_state.history.insert(0, {
        "Time": datetime.now().strftime(
            "%d-%m-%Y %H:%M:%S"
        ),
        "Source": source,
        "Predicted Defect": prediction,
        "Confidence": f"{confidence:.2f}%",
        "Actual Defect": actual if actual else "Not provided"
    })


def activate_input(input_id):

    if st.session_state.active_input_id != input_id:

        st.session_state.active_input_id = input_id

        st.session_state.last_result = None


# ==================================================
# RESULT DISPLAY
# ==================================================

def show_prediction_result(
    wafer,
    prediction,
    confidence,
    class_probabilities,
    actual=None
):

    st.markdown("### Analysis Result")

    image_col, result_col = st.columns(2)

    with image_col:

        st.markdown("**PREPROCESSED WAFER MAP**")

        fig, ax = plt.subplots(figsize=(4, 4))

        fig.patch.set_facecolor("#10243B")
        ax.set_facecolor("#10243B")

        ax.imshow(
            wafer,
            cmap="viridis",
            interpolation="nearest",
            vmin=0,
            vmax=2
        )

        ax.axis("off")

        st.pyplot(fig)
        plt.close(fig)

    with result_col:

        st.markdown("**CNN PREDICTION**")

        st.metric("Predicted Defect", prediction)

        st.metric(
            "Model Confidence",
            f"{confidence:.2f}%"
        )

        st.progress(
            min(max(confidence / 100, 0), 1)
        )

        if actual is not None:

            st.write(f"Actual class: **{actual}**")

            if prediction == actual:
                st.success(
                    "Prediction matches the actual label."
                )
            else:
                st.warning(
                    "Prediction does not match the actual label."
                )

    st.divider()

    st.markdown("### Class Probability Distribution")

    probability_df = pd.DataFrame({
        "Defect Class": list(class_probabilities.keys()),
        "Probability (%)": list(class_probabilities.values())
    })

    probability_df = probability_df.sort_values(
        "Probability (%)",
        ascending=False
    )

    st.dataframe(
        probability_df,
        use_container_width=True,
        hide_index=True
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    fig.patch.set_facecolor("#10243B")
    ax.set_facecolor("#10243B")

    ax.bar(
        probability_df["Defect Class"],
        probability_df["Probability (%)"]
    )

    ax.set_ylabel("Probability (%)", color="white")
    ax.set_ylim(0, 105)

    ax.tick_params(
        axis="x",
        colors="white",
        rotation=30
    )

    ax.tick_params(axis="y", colors="white")

    ax.spines["bottom"].set_color("#52677A")
    ax.spines["left"].set_color("#52677A")

    ax.grid(axis="y", alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)


# ==================================================
# LOAD MODEL
# ==================================================

try:

    model, classes = load_model()

except Exception as error:

    st.error(f"Unable to load CNN model: {error}")
    st.stop()


# ==================================================
# SIDEBAR
# ==================================================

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

    st.write("Architecture: CNN")
    st.write("Input: 64 × 64")
    st.write("Image: Grayscale")
    st.write(f"Classes: {len(classes)}")
    st.write("Framework: PyTorch")

    st.divider()

    st.caption("THE INVISIBLE DEFECT | 2026")


# ==================================================
# COMMON HEADER
# ==================================================

st.markdown("### AI-POWERED SEMICONDUCTOR ANALYSIS")

st.title("🔬 THE INVISIBLE DEFECT")

st.caption(
    "Intelligent wafer map classification and defect analysis platform"
)

st.divider()


# ==================================================
# PAGE 1: OVERVIEW
# ==================================================

if page == "Overview":

    st.header("System Overview")

    st.caption(
        "Your semiconductor wafer intelligence at a glance."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("TEST ACCURACY", TEST_ACCURACY)
    col2.metric("DEFECT CLASSES", "09")
    col3.metric("TEST SAMPLES", TEST_SAMPLES)
    col4.metric("INPUT SIZE", "64 × 64")

    st.divider()

    left, right = st.columns([1.3, 1])

    with left:

        st.subheader("What This System Does")

        with st.container(border=True):

            st.markdown("#### 01 · Wafer Map Input")

            st.write(
                "Accepts a test dataset sample or a validated "
                "single-channel categorical PNG wafer map."
            )

            st.divider()

            st.markdown("#### 02 · CNN Analysis")

            st.write(
                "Processes wafer patterns through the "
                "trained convolutional neural network."
            )

            st.divider()

            st.markdown("#### 03 · Defect Classification")

            st.write(
                "Predicts one of nine wafer map categories "
                "and calculates model confidence."
            )

            st.divider()

            st.markdown("#### 04 · Result Visualization")

            st.write(
                "Displays the predicted class, confidence "
                "and class probability distribution."
            )

    with right:

        st.subheader("Supported Classes")

        with st.container(border=True):

            for i, defect in enumerate(classes, start=1):

                st.markdown(f"**{i:02d}**　{defect}")

                if i != len(classes):
                    st.divider()

    st.info(
        "Model evaluation accuracy: 94.97% on the "
        "independent WM-811K test dataset. "
        "Results on individual images may vary."
    )


# ==================================================
# PAGE 2: AI PREDICTION LAB
# ==================================================

elif page == "AI Prediction Lab":

    st.header("AI Prediction Workspace")

    st.caption(
        "Analyze wafer maps using the trained CNN classification model."
    )

    method = st.radio(
        "SELECT INPUT METHOD",
        [
            "Test Dataset Sample",
            "Upload Wafer Map Image"
        ],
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

        if not os.path.exists(data_path):

            activate_input("dataset_unavailable")

            st.warning(
                "Test dataset is not available on the cloud server."
            )

            st.info(
                "Please select 'Upload Wafer Map Image' "
                "to test the trained CNN model."
            )

        else:

            try:

                with np.load(data_path) as data:

                    X_test = data["X_test"]
                    y_test = data["y_test"]

                if len(X_test) == 0:

                    activate_input("empty_dataset")

                    st.warning("No test samples are available.")

                else:

                    st.subheader("Dataset Sample Analysis")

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

                    index = int(index)

                    input_id = f"dataset_{index}"

                    activate_input(input_id)

                    raw_wafer = X_test[index]

                    wafer = preprocess_wafer_array(raw_wafer)

                    label = np.asarray(y_test[index])

                    if label.ndim > 0 and label.size > 1:
                        label = int(np.argmax(label))
                    else:
                        label = int(label.item())

                    if not 0 <= label < len(classes):
                        raise ValueError(
                            "Dataset label is outside the valid class range."
                        )

                    actual = classes[label]

                    st.markdown(
                        f"**Selected sample:** #{index}"
                    )

                    if st.button(
                        "⚡ ANALYZE WAFER MAP",
                        type="primary",
                        key="dataset_analyze"
                    ):

                        prediction, confidence, probabilities = predict_wafer(
                            wafer,
                            model,
                            classes
                        )

                        st.session_state.last_result = {
                            "input_id": input_id,
                            "wafer": wafer.copy(),
                            "prediction": prediction,
                            "confidence": confidence,
                            "probabilities": probabilities,
                            "actual": actual
                        }

                        save_history(
                            f"Dataset sample #{index}",
                            prediction,
                            confidence,
                            actual
                        )

                    result = st.session_state.last_result

                    if (
                        result is not None
                        and result["input_id"] == input_id
                    ):

                        show_prediction_result(
                            result["wafer"],
                            result["prediction"],
                            result["confidence"],
                            result["probabilities"],
                            result["actual"]
                        )

            except Exception as error:

                st.error(
                    f"Unable to load or analyze dataset: {error}"
                )

    # ----------------------------------------------
    # UPLOAD IMAGE
    # ----------------------------------------------

    else:

        st.subheader("Upload Wafer Map")

        st.write(
            "Upload a single-channel grayscale categorical PNG "
            "with original pixel values 0, 1 and 2. "
            "Different valid resolutions are automatically resized "
            "to 64 × 64."
        )

        uploaded_file = st.file_uploader(
            "Choose wafer map PNG",
            type=["png"],
            key="wafer_upload"
        )

        if uploaded_file is None:

            activate_input("no_upload")

            st.info("Upload a valid wafer map PNG to begin.")

        else:

            file_bytes = uploaded_file.getvalue()

            file_hash = hashlib.sha256(
                file_bytes
            ).hexdigest()

            input_id = f"upload_{file_hash}"

            activate_input(input_id)

            try:

                uploaded_file.seek(0)

                wafer, original_size = load_encoded_wafer_png(
                    uploaded_file
                )

                image_col, info_col = st.columns(2)

                with image_col:

                    st.markdown("**UPLOADED WAFER MAP**")

                    st.image(
                        wafer,
                        caption="Preprocessed 64 × 64 wafer map",
                        width=300
                    )

                with info_col:

                    st.markdown("**IMAGE VALIDATION**")

                    st.success("Image validation successful!")

                    st.write(
                        f"Original dimensions: **{original_size[0]} × "
                        f"{original_size[1]}**"
                    )

                    st.write("Processed dimensions: **64 × 64**")

                    st.write("Pixel encoding: **0, 1, 2**")

                    st.write("Resize method: **Nearest Neighbor**")

                if st.button(
                    "⚡ PREDICT UPLOADED WAFER",
                    type="primary",
                    key="upload_analyze"
                ):

                    prediction, confidence, probabilities = predict_wafer(
                        wafer,
                        model,
                        classes
                    )

                    st.session_state.last_result = {
                        "input_id": input_id,
                        "wafer": wafer.copy(),
                        "prediction": prediction,
                        "confidence": confidence,
                        "probabilities": probabilities,
                        "actual": None
                    }

                    save_history(
                        uploaded_file.name,
                        prediction,
                        confidence
                    )

                result = st.session_state.last_result

                if (
                    result is not None
                    and result["input_id"] == input_id
                ):

                    show_prediction_result(
                        result["wafer"],
                        result["prediction"],
                        result["confidence"],
                        result["probabilities"],
                        result["actual"]
                    )

            except Exception as error:

                st.error(f"Unable to process image: {error}")


# ==================================================
# PAGE 3: MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.header("Model Performance Analytics")

    st.caption(
        "Evaluation results from the trained CNN model."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Test Accuracy", "94.97%")
    col2.metric("Macro F1-Score", "0.80")
    col3.metric("Weighted F1-Score", "0.95")

    st.divider()

    st.subheader("Classification Report")

    report = pd.DataFrame({
        "Defect Class": [
            "Center", "Donut", "Edge-Loc", "Edge-Ring",
            "Loc", "Near-full", "Random", "Scratch", "none"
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
        "Support": [
            644, 83, 779, 1452, 539,
            22, 130, 179, 22115
        ]
    })

    st.dataframe(
        report,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Class-wise F1-Score")

    fig, ax = plt.subplots(figsize=(10, 4))

    fig.patch.set_facecolor("#10243B")
    ax.set_facecolor("#10243B")

    ax.bar(
        report["Defect Class"],
        report["F1-Score"]
    )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1-Score", color="white")
    ax.set_xlabel("Defect Class", color="white")

    ax.tick_params(axis="x", colors="white", rotation=30)
    ax.tick_params(axis="y", colors="white")

    ax.spines["bottom"].set_color("#52677A")
    ax.spines["left"].set_color("#52677A")

    ax.grid(axis="y", alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("Confusion Matrix")

    confusion_path = os.path.join(
        BASE_DIR,
        "models",
        "confusion_matrix.png"
    )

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

    st.header("Prediction History")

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

    st.header("About The Invisible Defect")

    st.subheader(
        "AI-Powered Semiconductor Wafer Defect Detection"
    )

    st.write(
        "The Invisible Defect is a deep-learning-based "
        "wafer map classification system designed to identify "
        "semiconductor manufacturing defect patterns using "
        "a Convolutional Neural Network."
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.subheader("Technology Stack")

            st.write("Python")
            st.write("PyTorch")
            st.write("Convolutional Neural Network")
            st.write("NumPy")
            st.write("Pandas")
            st.write("Matplotlib")
            st.write("Streamlit")

    with col2:

        with st.container(border=True):

            st.subheader("Dataset")

            st.write("WM-811K wafer map dataset")

            st.subheader("Model Configuration")

            st.write("Input dimensions: 64 × 64")
            st.write("Image type: Grayscale")
            st.write("Output categories: 9")
            st.write("Evaluation accuracy: 94.97%")

    st.divider()

    st.success(
        "THE INVISIBLE DEFECT | "
        "Detecting hidden wafer patterns through AI."
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown("### THE INVISIBLE DEFECT")

st.caption(
    "CNN-BASED SEMICONDUCTOR WAFER MAP CLASSIFICATION"
)

st.caption(
    "AI • DEEP LEARNING • DEFECT INTELLIGENCE"
)
