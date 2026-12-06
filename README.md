# Handwritten Digit Recognition

A computer vision and machine learning project that recognizes handwritten digits from uploaded images using **OpenCV**, **K-Nearest Neighbors (KNN)**, and **Streamlit**.

## Live Demo

[Add your deployed Streamlit URL here after deployment:

`https://your-app-name.streamlit.app/`](https://handwritten-digit-recognition-o8ny2tmm7ic8wqgj7mxmwd.streamlit.app/)

## Project Overview

The application accepts an image containing a handwritten digit and prepares it for a trained KNN classifier.

The core inference workflow follows the same preprocessing approach used for the training notebook:

```text
Input Image
    ↓
Grayscale
    ↓
Resize to 28 × 28
    ↓
Flatten to 784 features
    ↓
K-Nearest Neighbors
    ↓
Predicted Digit (0–9)
```

The Streamlit interface also displays the processed 28 × 28 image, prediction confidence/probabilities when supported by the model, and the top predictions.

## Model

**Algorithm:** K-Nearest Neighbors (KNN)

**Input:** 28 × 28 grayscale image

**Features:** 784 pixel values

**Output:** Digit from 0 to 9

The model is saved with `joblib` as:

```text
mnist_knn_model.pkl
```

## Image Preprocessing

The training and default inference preprocessing are intentionally kept simple and consistent:

1. Read the image in grayscale.
2. Resize it to `28 × 28`.
3. Flatten the image into a 784-value feature vector.
4. Pass the feature vector to KNN.

The application also contains an **experimental auto-crop option** for photographs where the handwritten digit occupies only part of the image. This option is an inference-time enhancement and does not change the trained KNN model.

## Technologies Used

- Python
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Joblib
- Pillow
- Streamlit

## Project Structure

```text
handwritten-digit-recognition/
│
├── app.py
├── mnist_knn_model.pkl
├── requirements.txt
├── Image.ipynb
├── train_model.py
├── README.md
└── .gitignore
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/handwritten-digit-recognition.git
cd handwritten-digit-recognition
```

### 2. Create a virtual environment

```bash
python3.11 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Streamlit

```bash
streamlit run app.py
```

The application will open in your browser.

## Model Training

The training workflow is documented in `Image.ipynb`.

The repository also contains `train_model.py` to recreate the deployment model from the digit-image dataset.

The training script:

- loads digit images from digit-labelled folders,
- reads them as grayscale images with OpenCV,
- resizes them to `28 × 28`,
- flattens them into 784 features,
- performs an 80/20 stratified train/test split,
- trains `KNeighborsClassifier`,
- evaluates the model,
- saves the trained model and metadata to `mnist_knn_model.pkl`.

## Application Features

- Image upload
- Grayscale conversion
- 28 × 28 model-input preview
- KNN digit prediction
- Prediction confidence/probability display
- Top-3 predictions
- Experimental automatic digit cropping
- Responsive Streamlit dashboard
- Model-processing explanation

## Future Improvements

- Improve preprocessing for real-world photographs
- Add automatic perspective correction
- Add background removal and better digit segmentation
- Compare KNN with CNN-based models
- Add a drawing canvas for handwritten digits
- Add a confusion matrix and detailed model evaluation dashboard
- Improve performance for low-quality camera images

## Author

**Harireddy Velpur**

Built as a computer vision and machine learning portfolio project using Python, OpenCV, Scikit-learn, and Streamlit.
