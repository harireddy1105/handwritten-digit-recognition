import streamlit as st
import numpy as np
import joblib
from preprocessing import load_gray, preprocess_image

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
# Preprocessing (see preprocessing.py)
# =========================================================
def preprocess_uploaded_image(uploaded_file, mode):
    gray = load_gray(uploaded_file)
    return preprocess_image(gray, mode)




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
            "Auto-crop digit (experimental)",
            "Notebook preprocessing",
        ],
        index=0,
        help=(
            "Auto-crop finds the digit, removes the page background and "
            "centres it like MNIST. Use it for photos and scans. Notebook "
            "preprocessing is a plain resize, best for images that are "
            "already a small, centred, MNIST-style digit. In both modes "
            "dark-ink-on-light-paper images are inverted to match the "
            "training data."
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
            "3️⃣ Match MNIST polarity (white digit, black background)",
            "4️⃣ Resize to 28 × 28",
            "5️⃣ Flatten to 784 features",
            "6️⃣ KNN prediction",
        ]
    else:
        steps = [
            "1️⃣ Upload image",
            "2️⃣ Convert to grayscale",
            "3️⃣ Match MNIST polarity (white digit, black background)",
            "4️⃣ Detect handwritten digit",
            "5️⃣ Remove page background",
            "6️⃣ Fit in 20 × 20 box, centre of mass on 28 × 28",
            "7️⃣ Flatten to 784 features",
            "8️⃣ KNN prediction",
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
                "✅ Image resized to 28 × 28 using the training pipeline."
            )
        elif result["detected"]:
            st.success(
                "✅ Digit detected and isolated using experimental auto-cropping."
            )
        else:
            st.warning(
                "⚠️ Auto-crop could not reliably isolate the digit. "
                "Plain resize was used instead, so the result may be unreliable."
            )

        st.caption(
            f"Preprocessing mode: **{result['mode']}** · "
            + (
                "colors inverted to match MNIST (dark ink on light paper detected)"
                if result["inverted"]
                else "colors already match MNIST (light digit on dark background)"
            )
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
                st.markdown("**2. Detected Digit (MNIST colors)**")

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
                        Neighbor agreement: {confidence_text}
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
            st.subheader("📊 Neighbor Votes per Class")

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

                st.caption(
                    "KNN uses k = 5 neighbors, so these are vote shares "
                    "(multiples of 20%), not calibrated confidence."
                )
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
                    This mode matches the training notebook: grayscale →
                    resize to 28 × 28 → flatten → KNN, with one addition:
                    images with a light background are inverted, because
                    the training digits are white on black.
                    """
                )
            else:
                st.write(
                    """
                    Auto-crop is inference-time preprocessing for photographed
                    pages. It inverts the image to MNIST colors, isolates the
                    digit, scales it into a 20 × 20 box and centres it by
                    center of mass on a 28 × 28 canvas, as MNIST does. It does
                    not change the trained KNN model or the .pkl artifact.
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
