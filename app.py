import streamlit as st
import cv2
import numpy as np
import joblib
from PIL import Image

# =========================================================
# Page Configuration
# =========================================================
st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# Custom UI
# =========================================================
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }

        .hero {
            padding: 2rem 2.2rem;
            border-radius: 20px;
            background: linear-gradient(135deg, #111827 0%, #1f2937 55%, #374151 100%);
            color: white;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 30px rgba(0,0,0,0.12);
        }

        .hero h1 {
            margin: 0;
            font-size: 2.35rem;
            font-weight: 800;
        }

        .hero p {
            margin: 0.6rem 0 0 0;
            color: #d1d5db;
            font-size: 1.02rem;
        }

        .result-card {
            padding: 1.6rem;
            border-radius: 20px;
            background: var(--secondary-background-color);
            border: 1px solid rgba(128,128,128,0.18);
            text-align: center;
            box-shadow: 0 8px 24px rgba(0,0,0,0.06);
        }

        .prediction {
            font-size: 6rem;
            font-weight: 900;
            line-height: 1;
            margin: 0.45rem 0;
        }

        .confidence {
            font-size: 1.15rem;
            font-weight: 700;
        }

        .metric-card {
            padding: 1rem;
            border-radius: 14px;
            background: var(--secondary-background-color);
            border: 1px solid rgba(128,128,128,0.18);
            text-align: center;
        }

        .metric-value {
            font-size: 1.5rem;
            font-weight: 800;
        }

        .metric-label {
            font-size: 0.82rem;
            opacity: 0.7;
        }

        .info-card {
            padding: 1.1rem 1.25rem;
            border-radius: 14px;
            background: var(--secondary-background-color);
            border: 1px solid rgba(128,128,128,0.18);
            margin-bottom: 1rem;
        }

        .step-card {
            padding: 0.9rem 1rem;
            border-radius: 12px;
            background: rgba(127,127,127,0.08);
            margin-bottom: 0.6rem;
        }

        .footer {
            text-align: center;
            opacity: 0.65;
            padding-top: 0.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# Model Loader
# =========================================================
@st.cache_resource
def load_model():
    artifacts = joblib.load("mnist_knn_model.pkl")

    if isinstance(artifacts, dict) and "model" in artifacts:
        return artifacts

    return {
        "model": artifacts,
        "image_size": (28, 28),
        "n_features": 784,
    }


# =========================================================
# Preprocessing
# =========================================================
def notebook_preprocess(image_array):
    """
    Exact preprocessing used in the training notebook:
    grayscale -> resize to 28x28 -> flatten.
    """
    resized = cv2.resize(
        image_array,
        (28, 28),
        interpolation=cv2.INTER_AREA,
    )
    flattened = resized.flatten()
    return resized, flattened


def auto_crop_digit(image_array):
    """
    Experimental preprocessing for photographs.

    Detects dark ink, removes most background, finds the complete
    handwritten digit, and returns a crop.
    """
    blurred = cv2.GaussianBlur(image_array, (5, 5), 0)

    # Dark ink -> white foreground.
    _, mask = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    # Remove tiny noise while preserving connected strokes.
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    h, w = image_array.shape
    image_area = h * w

    candidates = []

    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)

        if area < image_area * 0.0002:
            continue

        if bw < 10 or bh < 10:
            continue

        if bw > w * 0.80 or bh > h * 0.80:
            continue

        # Prefer contours that are reasonably large and near the center.
        cx = x + bw / 2
        cy = y + bh / 2

        distance = np.sqrt(
            ((cx - w / 2) / w) ** 2
            + ((cy - h / 2) / h) ** 2
        )

        score = (bw * bh) / (1.0 + 2.5 * distance)
        candidates.append((score, x, y, bw, bh))

    if not candidates:
        return None, None, False

    _, x, y, bw, bh = max(candidates, key=lambda item: item[0])

    # Use a generous crop around the detected digit.
    pad = int(max(bw, bh) * 0.30)

    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + bw + pad)
    y2 = min(h, y + bh + pad)

    crop_gray = image_array[y1:y2, x1:x2]
    crop_mask = mask[y1:y2, x1:x2]

    # Clean background using the detected ink mask.
    # White background + dark ink is closer to typical digit-image format.
    clean = np.full_like(crop_gray, 255)
    clean[crop_mask > 0] = crop_gray[crop_mask > 0]

    return clean, (x1, y1, x2, y2), True


def normalize_digit(cropped):
    """
    Center the detected digit on a square canvas and resize to 28x28.
    """
    gray = cropped.copy()

    # Re-threshold lightly so the page texture does not dominate.
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, ink = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    ys, xs = np.where(ink > 0)

    if len(xs) > 0 and len(ys) > 0:
        x1, x2 = xs.min(), xs.max() + 1
        y1, y2 = ys.min(), ys.max() + 1

        # Add small internal padding around actual ink.
        pad = max(2, int(max(x2 - x1, y2 - y1) * 0.12))

        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(gray.shape[1], x2 + pad)
        y2 = min(gray.shape[0], y2 + pad)

        gray = gray[y1:y2, x1:x2]

    h, w = gray.shape
    side = max(h, w)

    canvas = np.full((side, side), 255, dtype=np.uint8)

    y_offset = (side - h) // 2
    x_offset = (side - w) // 2

    canvas[
        y_offset:y_offset + h,
        x_offset:x_offset + w,
    ] = gray

    resized = cv2.resize(
        canvas,
        (28, 28),
        interpolation=cv2.INTER_AREA,
    )

    return resized


def preprocess_uploaded_image(uploaded_file, mode):
    pil_image = Image.open(uploaded_file).convert("L")
    image_array = np.array(pil_image)

    if mode == "Notebook preprocessing":
        resized, flattened = notebook_preprocess(image_array)

        return {
            "original": image_array,
            "cropped": image_array,
            "processed": resized,
            "features": flattened,
            "detected": False,
            "mode": "Notebook preprocessing",
        }

    cropped, bbox, detected = auto_crop_digit(image_array)

    if detected and cropped is not None:
        resized = normalize_digit(cropped)
        flattened = resized.flatten()

        return {
            "original": image_array,
            "cropped": cropped,
            "processed": resized,
            "features": flattened,
            "bbox": bbox,
            "detected": True,
            "mode": "Auto-crop digit",
        }

    # Safe fallback.
    resized, flattened = notebook_preprocess(image_array)

    return {
        "original": image_array,
        "cropped": image_array,
        "processed": resized,
        "features": flattened,
        "bbox": None,
        "detected": False,
        "mode": "Notebook preprocessing (fallback)",
    }


# =========================================================
# Header
# =========================================================
st.markdown(
    """
    <div class="hero">
        <h1>✍️ Handwritten Digit Recognition</h1>
        <p>
            Computer vision + K-Nearest Neighbors for recognizing handwritten
            digits from uploaded images.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# Sidebar
# =========================================================
with st.sidebar:
    st.header("⚙️ Model Settings")

    st.markdown("### Preprocessing")

    preprocessing_mode = st.radio(
        "Choose image preprocessing",
        [
            "Notebook preprocessing",
            "Auto-crop digit (experimental)",
        ],
        index=0,
        help=(
            "Notebook preprocessing exactly follows the original training "
            "workflow. Auto-crop is an experimental enhancement for photos "
            "where the digit occupies only part of the image."
        ),
    )

    st.markdown("---")

    st.markdown("### 🧠 Model")
    st.write("**Algorithm:** K-Nearest Neighbors")
    st.write("**Input:** 784 pixel features")
    st.write("**Output:** Digit 0–9")

    st.markdown("### 🔄 Processing Flow")

    if preprocessing_mode == "Notebook preprocessing":
        steps = [
            "1️⃣ Upload image",
            "2️⃣ Convert to grayscale",
            "3️⃣ Resize to 28 × 28",
            "4️⃣ Flatten to 784 features",
            "5️⃣ KNN prediction",
        ]
    else:
        steps = [
            "1️⃣ Upload image",
            "2️⃣ Convert to grayscale",
            "3️⃣ Detect handwritten digit",
            "4️⃣ Remove page background",
            "5️⃣ Resize to 28 × 28",
            "6️⃣ Flatten to 784 features",
            "7️⃣ KNN prediction",
        ]

    for step in steps:
        st.markdown(
            f'<div class="step-card">{step}</div>',
            unsafe_allow_html=True,
        )

# =========================================================
# Upload
# =========================================================
uploaded_file = st.file_uploader(
    "Upload a handwritten digit image",
    type=["png", "jpg", "jpeg", "webp"],
    help="For best results, upload one clearly visible handwritten digit.",
)

if uploaded_file is None:
    st.info("👆 Upload an image to start prediction.")

    st.markdown(
        """
        <div class="info-card">
            <b>Best results:</b> Use one clearly visible handwritten digit.
            A clean image with good contrast will give the model a better input.
        </div>
        """,
        unsafe_allow_html=True,
    )

else:
    try:
        artifacts = load_model()
        model = artifacts["model"]

        result = preprocess_uploaded_image(
            uploaded_file,
            preprocessing_mode,
        )

        original = result["original"]
        cropped = result["cropped"]
        processed = result["processed"]
        flattened = result["features"]

        # =================================================
        # Prediction
        # =================================================
        prediction = model.predict([flattened])[0]

        probabilities = None
        confidence = None

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba([flattened])[0]
            confidence = float(np.max(probabilities))

        # =================================================
        # Status
        # =================================================
        if preprocessing_mode == "Notebook preprocessing":
            st.success(
                "✅ Image prepared using the same preprocessing used during training."
            )
        elif result["detected"]:
            st.success(
                "✅ Digit detected and isolated using experimental auto-cropping."
            )
        else:
            st.warning(
                "⚠️ Auto-crop could not reliably isolate the digit. "
                "Notebook preprocessing was used instead."
            )

        st.caption(
            f"Preprocessing mode: **{result['mode']}**"
        )

        # =================================================
        # Image Processing
        # =================================================
        st.subheader("🔍 Image Processing")

        c1, c2, c3 = st.columns(3, gap="large")

        with c1:
            st.markdown("**1. Original Image**")
            st.image(
                original,
                use_container_width=True,
            )

        with c2:
            if preprocessing_mode == "Notebook preprocessing":
                st.markdown("**2. Grayscale Input**")
            else:
                st.markdown("**2. Detected Digit**")

            st.image(
                cropped,
                use_container_width=True,
            )

        with c3:
            st.markdown("**3. 28 × 28 Model Input**")
            st.image(
                processed,
                caption="784 pixels after flattening",
                width=250,
            )

        st.divider()

        # =================================================
        # Prediction + Probability
        # =================================================
        left, right = st.columns([0.9, 1.25], gap="large")

        with left:
            st.subheader("🎯 Prediction")

            confidence_text = (
                f"{confidence * 100:.2f}%"
                if confidence is not None
                else "N/A"
            )

            st.markdown(
                f"""
                <div class="result-card">
                    <div>Predicted Digit</div>
                    <div class="prediction">{prediction}</div>
                    <div class="confidence">
                        Confidence: {confidence_text}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.write("")

            m1, m2 = st.columns(2)

            with m1:
                st.markdown(
                    """
                    <div class="metric-card">
                        <div class="metric-value">28×28</div>
                        <div class="metric-label">Model Image Size</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with m2:
                st.markdown(
                    """
                    <div class="metric-card">
                        <div class="metric-value">784</div>
                        <div class="metric-label">Input Features</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with right:
            st.subheader("📊 Class Probabilities")

            if probabilities is not None:
                probability_data = {
                    str(i): float(probabilities[i])
                    for i in range(len(probabilities))
                }

                st.bar_chart(
                    probability_data,
                    height=320,
                )

                top_indices = np.argsort(probabilities)[::-1][:3]

                st.markdown("**Top 3 predictions**")

                for rank, idx in enumerate(top_indices, start=1):
                    st.write(
                        f"**{rank}. Digit {idx}** — "
                        f"{probabilities[idx] * 100:.2f}%"
                    )
            else:
                st.info(
                    "The loaded model does not provide class probabilities."
                )

        st.success(
            f"Prediction completed successfully: **{prediction}**"
        )

        # =================================================
        # Explanation
        # =================================================
        with st.expander("ℹ️ How this prediction works"):
            st.write(
                """
                The KNN model expects a 28 × 28 grayscale image, which
                becomes 784 pixel features after flattening.
                """
            )

            if preprocessing_mode == "Notebook preprocessing":
                st.write(
                    """
                    This mode uses the same inference preprocessing as the
                    training notebook: grayscale → resize to 28 × 28 →
                    flatten → KNN.
                    """
                )
            else:
                st.write(
                    """
                    Auto-crop is an additional inference-time preprocessing
                    step for photographed pages. It does not change the
                    trained KNN model or the .pkl artifact.
                    """
                )

    except FileNotFoundError:
        st.error(
            "Model file `mnist_knn_model.pkl` was not found. "
            "Place the `.pkl` file in the same folder as `app.py`."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# =========================================================
# Footer
# =========================================================
st.divider()

st.markdown(
    """
    <div class="footer">
        Built with Python • OpenCV • Scikit-learn • KNN • Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
