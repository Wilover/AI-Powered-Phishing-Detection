# AI-Powered Phishing Detection

## Project Overview
This repository implements an end-to-end supervised machine learning pipeline for classifying URLs and websites as legitimate or phishing using Logistic Regression, Random Forest, and Gradient Boosting. It automates data cleaning, stratified splitting, `GridSearchCV` hyperparameter tuning, 5-fold cross-validation, and visualization generation.

## Requirements
- Python 3.10+
- Install dependencies:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

## Folder Structure
```text
Solo-CSIT375-report/
  data/            dataset + clean_data.csv
  preprocess.py    cleaning and splitting
  train_models.py  trains and saves models
  evaluate.py      metrics, CV, plots
  main.py          runs the full pipeline
  results/         figures and tables
  README.md
```

## How to Run
1. Place the raw dataset CSV file inside the `data/` folder.
2. Execute the full pipeline from the project root:
```bash
python main.py
```
3. Expected runtime is ~15-45 seconds. All trained models, metrics tables (`model_comparison.csv`), and plots (`figure1_eda_correlation.png`, `confusion_matrices.png`, `figure2_feature_importance.png`) are saved automatically to `results/`.
