# Brain Functional Connectivity Analysis: CN vs. MCI Classification 🧠
**B.Tech Project - I | Data Science & Artificial Intelligence**

[![Python 3.x](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![FSL](https://img.shields.io/badge/FSL-Neuroimaging-orange.svg)](https://fsl.fmrib.ox.ac.uk/fsl/fslwiki)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-yellow.svg)](https://scikit-learn.org/)
[![Deep Learning](https://img.shields.io/badge/Deep%20Learning-CNN-red.svg)]()

## 📌 Project Overview
This repository contains the source code, preprocessing pipelines, and machine learning models for our B.Tech Project - I. The primary objective is the automated binary classification of **Cognitively Normal (CN)** individuals versus those with **Mild Cognitive Impairment (MCI)** using resting-state functional MRI (rs-fMRI) data from the ADNI dataset.

By leveraging **Functional Connectivity (FC)** and **Dynamic Functional Connectivity (dFC)**, we construct functional brain networks to identify statistical and topological biomarkers that characterize the prodromal stages of cognitive decline.

---

## 📂 Repository Structure

```text
brain-functional-connectivity/
├── src/
│   ├── preprocessing/
│   │   ├── cn_pipeline/        # FSL scripts for CN data (FNIRT, parcellation, etc.)
│   │   └── mci_pipeline/       # FSL scripts & ROI mismatch fixes for MCI data
│   └── training_pipeline/      # Core ML/DL models and feature extraction
├── results/
│   ├── figures/                # t-SNE, PCA, GradCAM, and Network Resilience plots
│   └── reports/                # Statistical benchmarks and experiment logs
├── notebooks/                  # Jupyter notebooks for EDA
├── .gitignore                  # Ignores heavy NIfTI/Zip datasets and environments
└── README.md                   # Project documentation
```

---

## ⚙️ Methodology & Pipeline

### 1. Neuroimaging Preprocessing (FSL)
Raw structural and functional NIfTI files undergo a rigorous preprocessing pipeline:
- Brain Extraction & Tissue Segmentation
- Motion Correction & Co-registration
- MNI Space Normalization (using FNIRT)
- Nuisance Regression & Bandpass Filtering
- Parcellation into Regions of Interest (ROIs)

> **Note:** Preprocessing for CN and MCI are handled in parallel pipelines to manage computational load and address specific ROI mismatches.

### 2. Feature Extraction
- **Static Functional Connectivity (FC):** Pearson correlation matrices over the entire time-series.
- **Dynamic Functional Connectivity (dFC):** Sliding-window approach to capture temporal fluctuations in brain networks.
- **Graph Theory Metrics:** Network resilience, node degree, and clustering coefficients.

### 3. Machine Learning & Deep Learning
We conduct several experiments to benchmark classification performance:
- **Exp 1–3:** PCA variance analysis, t-SNE clustering, Linear SVMs and Graph Theory analysis.
- **Exp 4:** Advanced Data Augmentation and Ensemble Classifiers.
- **Exp 5–6:** 3D Convolutional Neural Networks (3D-CNNs).
- **Exp 7:** Explainability using GradCAM to visualize regions heavily weighted by the models.

---

## 🚀 Setup & Installation

**1. Clone the repository:**
```bash
git clone https://github.com/kinshuk18/brain-functional-connectivity.git
cd brain-functional-connectivity
```

**2. Set up a virtual environment:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**3. Install dependencies:**
```bash
pip install numpy pandas scikit-learn nilearn networkx
```
> A `requirements.txt` will be added shortly.

---

## 💻 Usage Instructions

**To run the Preprocessing Pipeline:**
> Ensure FSL is installed and sourced in your bash environment.
```bash
cd src/preprocessing/cn_pipeline
bash run_all_fnirt.sh
```

**To run the Training Pipeline:**
```bash
cd src/training_pipeline
python run_pipeline.py
```

---

## 📊 Results & Visualizations
Generated benchmarks, model weights, and visualizations (Glass Brain plots, network resilience charts, and GradCAM heatmaps) are automatically saved to the `results/` directory during pipeline execution.

---

## 👥 Team
- **Kinshuk Gupta**
- **Balthi Reethika**
- **Dereddy Srividhya**

**Course:** B.Tech Project - I
**Major:** Data Science & Artificial Intelligence
