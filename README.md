# Synthetic Healthcare Data Generation using CTGAN and TVAE

## Project Overview

This project generates realistic synthetic healthcare data using advanced generative models while preserving statistical fidelity and reducing privacy risks.

The project compares:
- CTGAN (Conditional Tabular GAN)
- TVAE (Tabular Variational Autoencoder)

The generated synthetic data preserves:
- numerical distributions
- categorical distributions
- feature correlations
- healthcare expense patterns
- geographic patterns

The project also includes:
- fidelity evaluation
- privacy evaluation
- MLflow experiment tracking
- Streamlit deployment

---

## Features

- CTGAN implementation
- TVAE implementation
- Synthetic healthcare data generation
- Numerical fidelity evaluation
- Categorical fidelity evaluation
- KS Test evaluation
- Jensen-Shannon Divergence
- Correlation preservation
- Privacy evaluation
- MLflow experiment tracking
- Streamlit dashboard deployment

---

## Dataset

Dataset Used:
- Synthea Synthetic Patient Dataset

Dataset includes:
- demographic information
- healthcare expenses
- healthcare coverage
- geographic information
- patient survival information

---

## Tech Stack

- Python
- SDV
- PyTorch
- MLflow
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Streamlit

---

## Project Structure

```text
project/
│
├── data/
│   └── patients.csv
│
├── outputs/
│   ├── ctgan_model.pkl
│   ├── tvae_model.pkl
│   ├── synthetic_ctgan.csv
│   ├── synthetic_tvae.csv
│   ├── evaluation_results.json
│   ├── privacy_results.json
│   └── plots/
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── generator.py
│   ├── evaluation.py
│   └── privacy.py
│
├── app.py
├── main.py
├── requirements.txt
├── README.md
└── .gitignore