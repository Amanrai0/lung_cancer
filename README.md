# Lung Cancer Detection Using Deep Learning

## Overview
This project uses a Convolutional Neural Network based on **VGG16 Transfer Learning** to classify lung cancer histopathology images into three categories:

- Adenocarcinoma
- Benign
- Squamous Cell Carcinoma

The repository contains:

- `Untitled29 (1).ipynb` – Model training and evaluation notebook
- `app.py` – Streamlit web application for inference and deployment
- `My_Lung_Cancer_new_dataset_Model.h5` – Trained model (required for deployment)

---

## Dataset

The notebook downloads and uses the Lung Cancer Preprocessed Dataset from Kaggle.

### Classes
1. Adenocarcinoma
2. Benign
3. Squamous Carcinoma

Images are resized to **224 × 224** pixels for training and inference.

---

## Model Architecture

The model is built using:

- TensorFlow / Keras
- VGG16 pretrained on ImageNet
- Transfer Learning
- Fully Connected Classification Layers
- Dropout Regularization
- Early Stopping
- Learning Rate Scheduling

### Input Shape
```
224 × 224 × 3
```

### Output
Three-class softmax classification.

---

## Training Features

- Transfer Learning with VGG16
- Early Stopping
- Learning Rate Scheduler
- Validation Monitoring
- Accuracy and Loss Evaluation

---

## Installation

### Clone Repository
```bash
git clone <repository-url>
cd <repository-name>
```

### Install Dependencies
```bash
pip install tensorflow streamlit numpy matplotlib pandas seaborn
```

---

## Running the Streamlit Application

Make sure the trained model file is available:

```
My_Lung_Cancer_new_dataset_Model.h5
```

Run:

```bash
streamlit run app.py
```

---

## Application Workflow

1. Open the Streamlit app.
2. Navigate to **Disease Recognition**.
3. Upload a lung image.
4. Click **Predict**.
5. The application displays the predicted class.

---

## Project Structure

```text
.
├── Untitled29 (1).ipynb
├── app.py
├── My_Lung_Cancer_new_dataset_Model.h5
├── download.jpeg
└── README.md
```

---

## Technologies Used

- Python
- TensorFlow
- Keras
- Streamlit
- NumPy
- Matplotlib
- Pandas
- Seaborn

---

## Future Improvements

- Support for additional lung cancer classes
- Model explainability using Grad-CAM
- Confidence score visualization
- Cloud deployment
- Real-time prediction API

---

## Author

Developed as a Deep Learning project for lung cancer image classification and detection.
