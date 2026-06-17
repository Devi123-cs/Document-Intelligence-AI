# 📄 Autonomous Document Intelligence AI

An AI-powered document classification system that automatically identifies document types such as **email, invoice, memo, and resume** using a deep learning pipeline (CNN-based architecture).

---

## 🚀 Project Overview

This project builds an end-to-end **Document Intelligence System** capable of:

- Classifying scanned documents
- Extracting visual features from images
- Predicting document type using CNN
- Evaluating model performance using confusion matrix & classification report

---

## 🧠 Model Architecture

The system uses a deep learning CNN pipeline:

- Convolutional Layers → Feature Extraction
- ReLU Activation → Non-linearity
- MaxPooling → Dimensionality Reduction
- Fully Connected Layers → Classification

---

## 📂 Dataset

- Dataset: RVL-CDIP subset
- Classes used:
  - Email
  - Invoice
  - Memo
  - Resume

Each image is resized to **224×224** and converted to grayscale RGB format.

---

## ⚙️ Tech Stack

- Python 🐍
- PyTorch 🔥
- Torchvision
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

## 📊 Results

- Accuracy: ~77%
- Evaluation Metrics:
  - Precision
  - Recall
  - F1-score
- Confusion Matrix generated

---

## 📈 Visualizations

The project includes:

- Training vs Validation Accuracy Curve
- Training Loss Curve
- Confusion Matrix Heatmap

Saved inside `outputs/` folder.

---

## 🏗️ Project Structure
