"""Streamlit interface for the educational pneumonia detection prototype."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "pneumonia_model.keras"
OUTPUT_DIR = ROOT / "outputs"
IMAGE_SIZE = (224, 224)
DISCLAIMER = "This is an educational AI research prototype and is not a medical diagnostic device. Predictions should not be used for clinical decision-making or as a substitute for professional medical advice."

st.set_page_config(
    page_title="PneumoVision AI",
    page_icon=":material/health_and_safety:",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown("""<style>
body { background: #f4f7fb; }
.block-container { max-width: 1220px; padding-top: 2.25rem; padding-bottom: 3rem; }
.hero { background: linear-gradient(120deg,#0b2538 0%,#0f5268 55%,#1b8290 100%); color:white; padding:3.5rem 3.25rem; border-radius:24px; margin-bottom:1.5rem; box-shadow:0 18px 45px rgba(11,37,56,.18); }
.hero .eyebrow { color:#9de5e7; font-size:.78rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; margin-bottom:1rem; }
.hero h1 { font-size: clamp(2.4rem, 5vw, 4.8rem); line-height:1.02; margin:0 0 .8rem; letter-spacing:-.04em; }
.hero p { max-width: 700px; font-size:1.12rem; line-height:1.65; color:#d9f1f7; margin:0; }
.hero .hero-note { margin-top:1.5rem; color:#b9e4e7; font-size:.9rem; }
.card { background:white; border:1px solid #dce7ee; border-radius:16px; padding:1.35rem; margin-bottom:1rem; box-shadow:0 8px 24px rgba(16,42,67,.06); }
.feature-card { min-height:155px; }
.feature-number { display:inline-flex; align-items:center; justify-content:center; width:2rem; height:2rem; border-radius:999px; background:#e6f4f4; color:#147d88; font-size:.78rem; font-weight:800; letter-spacing:.04em; }
.metric { font-size:2rem; font-weight:750; color:#146c80; }
.muted { color:#607585; }
.section-kicker { color:#147d88; font-size:.78rem; font-weight:750; letter-spacing:.12em; text-transform:uppercase; }
.result-positive { background:#fff4f0; border:1px solid #f3c7bc; border-radius:16px; padding:1.4rem; }
.result-negative { background:#eefaf5; border:1px solid #b9e5d3; border-radius:16px; padding:1.4rem; }
.disclaimer { background:#fff8e8; border:1px solid #f1d99f; border-left:4px solid #e1a52a; padding:1rem 1.15rem; border-radius:10px; color:#5d4a22; margin-top:1.5rem; }
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess(image: Image.Image) -> tf.Tensor:
    image = image.convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32)[None, ...]
    return tf.keras.applications.efficientnet.preprocess_input(array)


def find_conv_layer(model: tf.keras.Model):
    backbone = next((layer for layer in model.layers if isinstance(layer, tf.keras.Model)), model)
    conv_layers = [layer for layer in backbone.layers if isinstance(layer, tf.keras.layers.Conv2D)]
    return conv_layers[-1] if conv_layers else None


def gradcam(model: tf.keras.Model, image_tensor: tf.Tensor) -> np.ndarray | None:
    target_layer = find_conv_layer(model)
    if target_layer is None:
        return None
    backbone = next((layer for layer in model.layers if isinstance(layer, tf.keras.Model)), model)
    feature_model = tf.keras.models.Model(backbone.input, [target_layer.output, backbone.output])
    with tf.GradientTape() as tape:
        conv_output, features = feature_model(image_tensor, training=False)
        prediction = features
        for layer in model.layers:
            if isinstance(layer, (tf.keras.layers.InputLayer, tf.keras.Model)):
                continue
            try:
                prediction = layer(prediction, training=False)
            except TypeError:
                prediction = layer(prediction)
        score = prediction[:, 0]
    gradients = tape.gradient(score, conv_output)
    if gradients is None:
        return None
    weights = tf.reduce_mean(gradients, axis=(1, 2))
    cam = tf.reduce_sum(weights[:, None, None, :] * conv_output, axis=-1)[0]
    cam = tf.maximum(cam, 0)
    maximum = tf.reduce_max(cam)
    cam = tf.where(maximum > 0, cam / maximum, cam)
    return tf.image.resize(cam[..., None], IMAGE_SIZE).numpy()[..., 0]


def overlay(image: Image.Image, heatmap: np.ndarray) -> Image.Image:
    from matplotlib import colormaps

    base = np.asarray(image.convert("RGB").resize(IMAGE_SIZE))
    normalized = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
    colored = (colormaps["jet"](normalized)[..., :3] * 255).astype(np.uint8)
    blended = np.clip(0.55 * base + 0.45 * colored, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def metric_value(metrics: dict, key: str) -> str:
    value = metrics.get(key)
    return "Unavailable" if value is None else f"{value:.3f}"


def home() -> None:
    st.markdown('<section class="hero"><div class="eyebrow">AI-assisted radiology research</div><h1>PneumoVision AI</h1><p>Explore an interpretable deep-learning workflow for classifying chest X-rays as NORMAL or PNEUMONIA.</p><div class="hero-note">EfficientNetB0  ·  Grad-CAM explanations  ·  Reproducible evaluation</div></section>', unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">What you can do</div>', unsafe_allow_html=True)
    cols = st.columns(3)
    features = [
        ("01", "Analyze an X-ray", "Upload a chest X-ray and receive a model prediction with confidence."),
        ("02", "Inspect the explanation", "Use Grad-CAM to explore which image regions influenced the result."),
        ("03", "Review the evidence", "See measured test metrics from the untouched evaluation split."),
    ]
    for col, (number, title, text) in zip(cols, features):
        with col:
            st.markdown(f'<div class="card feature-card"><div class="feature-number">{number}</div><h3>{title}</h3><p class="muted">{text}</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">How it works</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.write("Upload an X-ray  →  preprocess consistently  →  predict with EfficientNetB0  →  inspect Grad-CAM  →  review measured performance.")
    st.markdown(f'<div class="disclaimer"><strong>Important:</strong> {DISCLAIMER}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)


def detection() -> None:
    st.header("Chest X-ray analysis", icon=":material/monitor_heart:")
    st.caption("Upload one image to explore the model prediction and its visual explanation.")
    model = load_model()
    if model is None:
        st.warning("No trained model is available yet. Run `python train.py`, then `python evaluate.py`.", icon=":material/warning:")
        return
    st.markdown('<div class="section-kicker">Step 1 · Upload an image</div>', unsafe_allow_html=True)
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        uploaded = st.file_uploader("Choose a JPG, JPEG, or PNG chest X-ray", type=["jpg", "jpeg", "png"], help="For research demonstration only. Do not upload identifiable patient information.")
    with right:
        st.markdown('<div class="card"><strong>Before you begin</strong><p class="muted">Use a clear chest X-ray image. The model was trained on a specific public dataset and may not generalize to every clinical setting.</p></div>', unsafe_allow_html=True)
    if not uploaded: return
    try: image = Image.open(uploaded).convert("RGB")
    except (OSError, UnidentifiedImageError): st.error("This image could not be read. Please upload a valid JPG, JPEG, or PNG."); return
    st.markdown('<div class="section-kicker">Step 2 · Review and analyze</div>', unsafe_allow_html=True)
    preview, details = st.columns([1.05, 1], gap="large")
    with preview:
        st.image(image, caption="Uploaded chest X-ray", width="stretch")
    with details:
        st.write(f"**File:** `{uploaded.name}`")
        st.write(f"**Original size:** {image.width} × {image.height} pixels")
        analyze = st.button("Analyze image", type="primary", icon=":material/analytics:", width="stretch")
    if analyze:
        with st.spinner("Analyzing image..."):
            tensor = preprocess(image); probability = float(model.predict(tensor, verbose=0)[0][0]); threshold = 0.5
            metrics_path = OUTPUT_DIR / "metrics.json"
            if metrics_path.exists(): threshold = float(json.loads(metrics_path.read_text(encoding="utf-8")).get("threshold", threshold))
            label = "PNEUMONIA" if probability >= threshold else "NORMAL"; confidence = probability if label == "PNEUMONIA" else 1 - probability
            result_class = "result-positive" if label == "PNEUMONIA" else "result-negative"
            result_icon = "warning" if label == "PNEUMONIA" else "check_circle"
            st.markdown(f'<div class="{result_class}"><div class="section-kicker">Model result</div><h2>:material/{result_icon}: {label}</h2><div class="metric">{confidence:.1%}</div><p class="muted">Model probability for pneumonia: {probability:.1%} · Decision threshold: {threshold:.2f}</p></div>', unsafe_allow_html=True)
            try:
                cam = gradcam(model, tensor)
            except Exception as exc:
                print(f"Grad-CAM unavailable: {exc}")
                cam = None
            if cam is not None:
                st.subheader("Explanatory visualization", icon=":material/flare:"); st.caption("Grad-CAM indicates regions that influenced the model output. It does not prove disease or identify an exact clinical location.")
                cols = st.columns(2); cols[0].image(overlay(image, cam), caption="Grad-CAM overlay", width="stretch"); cols[1].image(Image.fromarray(np.uint8(255 * cam)), caption="Heatmap", width="stretch")
            else:
                st.info("The prediction is available, but the explanatory heatmap could not be generated for this model file.")
    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)


def performance() -> None:
    st.header("Model performance", icon=":material/analytics:")
    st.caption("Results from evaluation on the untouched test split. These metrics are research measurements, not clinical guarantees.")
    path = OUTPUT_DIR / "metrics.json"
    if not path.exists(): st.info("Metrics are not available until evaluation completes. Run `python evaluate.py`."); return
    metrics = json.loads(path.read_text(encoding="utf-8")); cols = st.columns(5)
    for col, title, key in zip(cols, ["Accuracy", "Precision", "Sensitivity", "F1 score", "ROC-AUC"], ["accuracy", "precision", "recall_sensitivity", "f1_score", "roc_auc"]):
        col.metric(title, metric_value(metrics, key))
    st.write(f"Specificity: **{metric_value(metrics, 'specificity')}**  ·  Locked threshold: **{metrics.get('threshold', 'Unavailable')}**  ·  Test images: **{metrics.get('test_images', 'Unavailable')}**")
    for filename, caption in [("confusion_matrix.png", "Confusion matrix"), ("roc_curve.png", "ROC curve"), ("training_history.png", "Training history")]:
        image_path = OUTPUT_DIR / filename
        if image_path.exists(): st.image(str(image_path), caption=caption)


def about() -> None:
    st.header("About the project", icon=":material/menu_book:")
    st.caption("A transparent educational research prototype for chest X-ray classification.")
    st.markdown("""**Problem.** PneumoVision AI studies binary classification of chest X-ray images into NORMAL and PNEUMONIA classes.

**Method.** Images are resized to 224 x 224 RGB inputs. EfficientNetB0 pretrained on ImageNet provides the feature backbone; a compact classification head is trained first, followed by controlled fine-tuning of its upper layers. Validation data is stratified from training data, while the original test split remains untouched for final evaluation.

**Interpretability.** Grad-CAM is included as an explanatory visualization, not as proof of disease, anatomy, or clinical localization.

**Dataset.** Public Chest X-Ray Images (Pneumonia) dataset, accessed through `hf-vision/chest-xray-pneumonia`, derived from the Kermany et al. work. Attribution and measured counts are recorded in `outputs/dataset_info.json` after acquisition.

**Limitations and future work.** Dataset shift, label quality, demographic representation, calibration, external validation, and clinical workflow integration require further study. Future work could include multi-site validation, calibration, uncertainty estimation, and review by medical experts.""")
    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)


with st.sidebar:
    st.markdown("## :material/health_and_safety: PneumoVision AI")
    st.caption("Chest X-ray research interface")
    st.markdown("---")
    view = st.radio("Navigate", ["HOME", "DETECTION", "MODEL PERFORMANCE", "ABOUT"], captions=["Overview and workflow", "Upload and analyze", "Metrics and charts", "Method and limitations"], label_visibility="visible")
    st.markdown("---")
    st.caption("Educational prototype · v1.0")
{"HOME": home, "DETECTION": detection, "MODEL PERFORMANCE": performance, "ABOUT": about}[view]()
