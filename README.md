# Predicting Social Media Addiction Levels Among GenZ Users

An enterprise-grade predictive analytics pipeline designed to classify social media addiction intensity levels (`Low`, `Medium`, `High`) among Generation Z users using a large-scale behavioral and psychological dataset.

---

## 🚀 Project Overview & Features

This project implements robust machine learning workflows to analyze digital behaviors, mental health proxies, and platform demographics. It evaluates and compares two advanced ensemble frameworks to deploy the most reliable predictive model.

### Key Features
* **Large-Scale Data Handling:** Optimized to ingest and preprocess a dataset containing 1,000,000 records (`genz_social_media_usage_1M.csv`).
* **Data Sanitization & QA:** Comprehensive checks for structural anomalies, including duplicate handling and missing value drop workflows.
* **Realistic Noise Injection:** Integrates customized Gaussian noise into continuous features (`daily_usage_hours` and `mental_health_score`) to simulate real-world human reporting inconsistencies and test model generalization.
* **Robust Feature Engineering:** Avoids the dummy variable trap via optimized One-Hot Encoding and properly scales continuous data to eliminate data leakage.
* **Advanced Ensemble Modeling:** Implements parallelized implementations of Random Forest and Gradient Boosted Trees (XGBoost).
* **Imbalance Compensation:** Natively addresses target class imbalances through automated sample and class weighting techniques.
* **Analytical Dashboard Insights:** Automated generation of Confusion Matrices and Top 10 Feature Importance plots for structural domain interpretability.

---

## 🛠️ Tech Stack & Dependencies

The analytics pipeline is developed inside the **Google Colab Cloud Environment** utilizing the following core libraries:

| Category | Library / Framework | Purpose |
| :--- | :--- | :--- |
| **Data Engineering** | `pandas`, `numpy` | High-performance data manipulation and numerical arrays |
| **Environment** | `google.colab`, `os` | Cloud Drive handshaking and system path validation |
| **Preprocessing & ML** | `scikit-learn` | Splitting, scaling, categorical encoding, and Random Forest modeling |
| **Gradient Boosting** | `xgboost` | High-efficiency gradient boosted sequential decision trees |
| **Visualization** | `matplotlib`, `seaborn` | Production-ready diagnostic heatmaps and performance charts |

---

## 📂 Pipeline Workflow & Architecture

[ Data Ingestion (Google Drive Mount) ]
│
▼
[ Data Cleaning (Nulls & Duplicates Purge) ]
│
▼
[ Realistic Noise Injection (Gaussian Scaling) ]
│
▼
[ Feature Engineering (Label & One-Hot Encoding) ]
│
▼
[ Train-Test Stratified Split & Standard Scaling ]
│
▼
┌──────────────┴──────────────┐
▼                             ▼
[ Random Forest Training ]   [ XGBoost Training ]
└──────────────┬──────────────┘
▼
[ Champion Model Selection (Macro F1-Score Optimize) ]
│
▼
[ Performance Visualizations (Confusion Matrix & Feature Top 10) ]

---

## 💻 Installation & Usage Guide

### Prerequisites
Ensure you have access to a Python 3 environment (locally or via Google Colab) with the required dependencies installed:
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn
