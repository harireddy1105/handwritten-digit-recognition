"""
Image preprocessing for the handwritten digit KNN model.

The training images (MNIST) are WHITE digits on a BLACK background.
Photos and scans are usually DARK ink on LIGHT paper, so every uploaded
image is first converted to MNIST polarity before it reaches the model.
"""

import cv2
import numpy as np
from PIL import Image, ImageOps


# ---------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------
def load_gray(uploaded_file) -> np.ndarray:
    """Open an upload as a grayscale uint8 array (EXIF-aware, alpha-safe)."""
    image = ImageOps.exif_transpose(Image.open(uploaded_file))

    # Transparent PNGs: paint onto white instead of letting alpha become black.
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, rgba)

    return np.array(image.convert("L"))


# ---------------------------------------------------------------------
# Polarity
# ---------------------------------------------------------------------
def to_mnist_polarity(gray: np.ndarray):
    """
    Return (image, was_inverted) with a dark background and bright digit.

    The background is the majority of the pixels, so the median decides:
    a bright median means paper (dark ink) -> invert.
    """
    if np.median(gray) > 127:
        return cv2.bitwise_not(gray), True
    return gray, False


# ---------------------------------------------------------------------
# Mode 1: plain resize (what the model was trained on, plus polarity fix)
# ---------------------------------------------------------------------
def notebook_preprocess(gray: np.ndarray):
    """
    polarity fix -> resize to 28x28 -> flatten.

    Images that are already MNIST-style pass through unchanged, so this
    matches the training pipeline exactly for those.
    """
    fixed, inverted = to_mnist_polarity(gray)
    resized = cv2.resize(fixed, (28, 28), interpolation=cv2.INTER_AREA)
    return resized, resized.flatten(), inverted


# ---------------------------------------------------------------------
# Mode 2: detect the digit, clean the background, MNIST-style centering
# ---------------------------------------------------------------------
def _ink_mask(gray_mnist: np.ndarray) -> np.ndarray:
    """Binary mask of the digit in an image with bright ink on dark paper."""
    blurred = cv2.GaussianBlur(gray_mnist, (5, 5), 0)
    _, mask = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def _pick_digit_box(mask: np.ndarray, max_fraction: float):
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    h, w = mask.shape
    image_area = h * w
    candidates = []

    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)

        if area < image_area * 0.0002:
            continue
        if bw < 10 or bh < 10:
            continue
        if bw > w * max_fraction or bh > h * max_fraction:
            continue

        # Prefer large contours near the centre of the frame.
        cx, cy = x + bw / 2, y + bh / 2
        distance = np.sqrt(((cx - w / 2) / w) ** 2 + ((cy - h / 2) / h) ** 2)
        score = (bw * bh) / (1.0 + 2.5 * distance)
        candidates.append((score, x, y, bw, bh))

    if not candidates:
        return None

    _, x, y, bw, bh = max(candidates, key=lambda item: item[0])
    return x, y, bw, bh


def auto_crop_digit(gray: np.ndarray):
    """
    Find the digit and return (crop, bbox, detected, inverted).

    The crop is bright ink on a black background (MNIST polarity) with the
    page texture removed. bbox is in the coordinates of the uploaded image.
    """
    fixed, inverted = to_mnist_polarity(gray)
    mask = _ink_mask(fixed)

    # First try ignoring huge blobs (page edges, shadows); if nothing is left
    # the digit probably fills the frame, so accept large contours too.
    box = _pick_digit_box(mask, 0.80) or _pick_digit_box(mask, 1.01)
    if box is None:
        return None, None, False, inverted

    x, y, bw, bh = box
    h, w = fixed.shape
    pad = int(max(bw, bh) * 0.30)

    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(w, x + bw + pad), min(h, y + bh + pad)

    crop = fixed[y1:y2, x1:x2]
    crop_mask = mask[y1:y2, x1:x2]

    clean = np.zeros_like(crop)
    clean[crop_mask > 0] = crop[crop_mask > 0]

    return clean, (x1, y1, x2, y2), True, inverted


def normalize_digit(cropped: np.ndarray) -> np.ndarray:
    """
    MNIST-style normalisation of a bright-on-dark digit crop:
    fit the digit into a 20x20 box (aspect ratio kept), place it on a
    28x28 canvas, then shift it so its centre of mass is at the centre.
    """
    blurred = cv2.GaussianBlur(cropped, (3, 3), 0)
    _, ink = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    ys, xs = np.where(ink > 0)

    if len(xs) == 0:
        return cv2.resize(cropped, (28, 28), interpolation=cv2.INTER_AREA)

    digit = cropped[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = digit.shape

    scale = 20.0 / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    digit = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((28, 28), dtype=np.uint8)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = digit

    # Centre of mass -> centre of the 28x28 field (integer shift, no blur).
    moments = cv2.moments(canvas.astype(np.float32))
    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        dx = int(round(13.5 - cx))
        dy = int(round(13.5 - cy))
        shift = np.float32([[1, 0, dx], [0, 1, dy]])
        canvas = cv2.warpAffine(
            canvas, shift, (28, 28), flags=cv2.INTER_NEAREST, borderValue=0
        )

    return canvas


# ---------------------------------------------------------------------
# Entry point used by the app
# ---------------------------------------------------------------------
def preprocess_image(gray: np.ndarray, mode: str):
    if mode == "Notebook preprocessing":
        resized, flattened, inverted = notebook_preprocess(gray)
        return {
            "original": gray,
            "cropped": gray,
            "processed": resized,
            "features": flattened,
            "bbox": None,
            "detected": False,
            "inverted": inverted,
            "mode": "Notebook preprocessing",
        }

    cropped, bbox, detected, inverted = auto_crop_digit(gray)

    if detected and cropped is not None:
        resized = normalize_digit(cropped)
        return {
            "original": gray,
            "cropped": cropped,
            "processed": resized,
            "features": resized.flatten(),
            "bbox": bbox,
            "detected": True,
            "inverted": inverted,
            "mode": "Auto-crop digit",
        }

    # Safe fallback.
    resized, flattened, inverted = notebook_preprocess(gray)
    return {
        "original": gray,
        "cropped": gray,
        "processed": resized,
        "features": flattened,
        "bbox": None,
        "detected": False,
        "inverted": inverted,
        "mode": "Notebook preprocessing (fallback)",
    }
