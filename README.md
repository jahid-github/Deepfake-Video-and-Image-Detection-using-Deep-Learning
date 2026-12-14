# Real-Time Deepfake Detection System using EfficientNet and Vision Transformers

A deep learning-based system for detecting deepfake images and videos using face detection, EfficientNet, and Vision Transformer models.

This project trains on **FaceForensics++** and evaluates on **Celeb-DF** to test how well the model generalizes to unseen deepfake data.

---

## Project Overview

Deepfakes are AI-generated or AI-manipulated videos/images where a person's face or expression is changed realistically. This project aims to classify media as:

* **Real**
* **Fake / Deepfake**

The system supports:

* Image-based deepfake detection
* Video-based deepfake detection
* Face extraction from frames
* EfficientNet baseline model
* Vision Transformer comparison
* Streamlit demo interface
* Cross-dataset evaluation

---

## Project Pipeline

```text
Video / Image
    ↓
Frame Extraction
    ↓
Face Detection using MTCNN
    ↓
Face Cropping and Preprocessing
    ↓
Model Training
    ↓
EfficientNet / Vision Transformer
    ↓
Real or Fake Prediction
```

---

## Dataset Strategy

This project uses a research-style dataset setup:

| Purpose    | Dataset         |
| ---------- | --------------- |
| Training   | FaceForensics++ |
| Validation | FaceForensics++ |
| Testing    | Celeb-DF        |

This allows cross-dataset testing, which is important because a professional deepfake detector should work on deepfakes it has not seen during training.

---

## Project Structure

```text
deepfake-detection-system/
│
├── app/
│   └── streamlit_app.py
│
├── configs/
│   └── default.yaml
│
├── data/
│   ├── raw/
│   │   ├── faceforensics/
│   │   └── celebdf/
│   │
│   ├── processed/
│   │   ├── train/
│   │   │   ├── real/
│   │   │   └── fake/
│   │   ├── val/
│   │   │   ├── real/
│   │   │   └── fake/
│   │   └── test/
│   │       ├── real/
│   │       └── fake/
│   │
│   └── sequences/
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_results_analysis.ipynb
│
├── outputs/
│   ├── checkpoints/
│   ├── plots/
│   ├── reports/
│   └── sample_predictions/
│
├── scripts/
│   ├── extract_frames.py
│   ├── crop_faces.py
│   ├── build_dataset.py
│   ├── train.py
│   ├── evaluate.py
│   ├── infer_image.py
│   └── infer_video.py
│
├── src/
│   ├── data/
│   │   ├── dataset.py
│   │   └── transforms.py
│   │
│   ├── models/
│   │   ├── efficientnet_model.py
│   │   ├── vit_model.py
│   │   └── cnn_lstm_model.py
│   │
│   ├── training/
│   │   ├── trainer.py
│   │   └── evaluator.py
│   │
│   └── utils/
│       ├── metrics.py
│       ├── plots.py
│       └── config.py
│
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

---

## Main Features

* Face detection using MTCNN
* Frame extraction from videos
* Face crop preprocessing
* EfficientNet-B0 baseline model
* Vision Transformer comparison
* Image-level prediction
* Video-level prediction
* Streamlit web demo
* Accuracy, precision, recall, F1-score, and ROC-AUC evaluation
* Confusion matrix and ROC curve generation

---

## Models Used

### 1. EfficientNet-B0

EfficientNet is used as the main baseline model because it is fast, lightweight, and effective for image classification.

### 2. Vision Transformer

Vision Transformer is used as an advanced comparison model to evaluate transformer-based image classification performance.

### 3. CNN + LSTM

CNN + LSTM is planned as an optional advanced model for temporal video-based deepfake detection.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/jahid-github/Deepfake-Video-and-Image-Detection-using-Deep-Learning.git
cd Deepfake-Video-and-Image-Detection-using-Deep-Learning
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Dataset Preparation

Expected processed dataset format:

```text
data/processed/
├── train/
│   ├── real/
│   └── fake/
├── val/
│   ├── real/
│   └── fake/
└── test/
    ├── real/
    └── fake/
```

Recommended dataset setup:

```text
FaceForensics++ → train and validation
Celeb-DF        → final testing
```

---

## Frame Extraction

Extract frames from videos:

```bash
python scripts/extract_frames.py \
  --input_dir data/raw/faceforensics \
  --output_dir data/frames/faceforensics \
  --frame_interval 10
```

---

## Face Cropping

Crop faces from extracted frames:

```bash
python scripts/crop_faces.py \
  --input_dir data/frames/faceforensics \
  --output_dir data/processed/train
```

---

## Training

Train EfficientNet:

```bash
python scripts/train.py \
  --config configs/default.yaml \
  --data_dir data/processed \
  --model_name efficientnet_b0
```

Train Vision Transformer:

```bash
python scripts/train.py \
  --config configs/default.yaml \
  --data_dir data/processed \
  --model_name vit_base_patch16_224
```

---

## Evaluation

Evaluate the trained model:

```bash
python scripts/evaluate.py \
  --checkpoint outputs/checkpoints/best_model.pt \
  --data_dir data/processed/test \
  --model_name efficientnet_b0
```

Evaluation metrics include:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Confusion matrix

---

## Image Inference

Run prediction on a single image:

```bash
python scripts/infer_image.py \
  --image_path samples/test_image.jpg \
  --checkpoint outputs/checkpoints/best_model.pt \
  --model_name efficientnet_b0
```

Example output:

```text
Prediction: FAKE
Confidence: 87.4%
```

---

## Video Inference

Run prediction on a video:

```bash
python scripts/infer_video.py \
  --video_path samples/test_video.mp4 \
  --checkpoint outputs/checkpoints/best_model.pt \
  --model_name efficientnet_b0
```

Example output:

```text
Final Prediction: FAKE
Average Fake Probability: 82.6%
Frames Analyzed: 24
```

---

## Streamlit Demo

Run the web app:

```bash
streamlit run app/streamlit_app.py
```

The demo allows users to:

* upload an image
* upload a video
* detect face regions
* classify media as real or fake
* view confidence score

---

## Results

| Model           | Dataset             | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| --------------- | ------------------- | -------: | --------: | -----: | -------: | ------: |
| EfficientNet-B0 | FaceForensics++ Val |      TBD |       TBD |    TBD |      TBD |     TBD |
| EfficientNet-B0 | Celeb-DF Test       |      TBD |       TBD |    TBD |      TBD |     TBD |
| ViT-Base        | FaceForensics++ Val |      TBD |       TBD |    TBD |      TBD |     TBD |
| ViT-Base        | Celeb-DF Test       |      TBD |       TBD |    TBD |      TBD |     TBD |

---

## Limitations

* Model performance depends heavily on dataset quality.
* Cross-dataset performance may be lower than validation performance.
* Frame-based prediction may miss temporal inconsistencies.
* MTCNN may fail on low-quality, blurry, or side-profile faces.
* Real-time performance depends on hardware.

---

## Future Improvements

* Add CNN + LSTM temporal model
* Add frequency-domain deepfake detection
* Add Grad-CAM explainability
* Improve robustness against compression and blur
* Deploy the demo using Streamlit Cloud or Hugging Face Spaces
* Add real-time webcam detection

---

## Tech Stack

* Python
* PyTorch
* TorchVision
* timm
* OpenCV
* MTCNN / facenet-pytorch
* scikit-learn
* Streamlit
* Matplotlib
* Pandas
* NumPy

---
