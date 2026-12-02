import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess(csv_path, output_clean_path="data/clean_data.csv"):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}. Place dataset_phishing.csv in data/.")

    df = pd.read_csv(csv_path)
    initial_rows = len(df)

    # Target column in Kaggle Web Page Phishing Detection Dataset is 'status' ('legitimate' / 'phishing')
    target_col = "status" if "status" in df.columns else [
        c for c in df.columns if c.lower() in ["status", "label", "class", "target", "phishing", "result"]
    ][0]

    # Map string labels ('phishing' -> 1, 'legitimate' -> 0) — compatible with Pandas 2.x & 3.x StringDtype
    if not pd.api.types.is_numeric_dtype(df[target_col]):
        df[target_col] = df[target_col].astype(str).str.strip().str.lower().map({
            "phishing": 1, "bad": 1, "malicious": 1, "1": 1,
            "legitimate": 0, "good": 0, "benign": 0, "0": 0
        })
    elif set(df[target_col].dropna().unique()) == {-1, 1}:
        df[target_col] = df[target_col].replace({-1: 0, 1: 1})

    # Drop raw 'url' string column and any other non-numeric identifier columns
    non_numeric_cols = [c for c in df.select_dtypes(exclude=[np.number]).columns if c != target_col]
    df = df.drop(columns=non_numeric_cols, errors="ignore")

    # Remove duplicates and missing values
    df = df.drop_duplicates().dropna()
    cleaned_rows = len(df)

    os.makedirs(os.path.dirname(output_clean_path), exist_ok=True)
    df.to_csv(output_clean_path, index=False)

    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)

    # 80/20 Stratified Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Fit StandardScaler strictly on training data to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    meta = {
        "dataset": "Web Page Phishing Detection Dataset (dataset_phishing.csv)",
        "initial_rows": initial_rows,
        "cleaned_rows": cleaned_rows,
        "duplicates_removed": initial_rows - cleaned_rows,
        "num_features": X.shape[1],
        "feature_names": X.columns.tolist(),
        "phishing_pct": round((y.mean()) * 100, 2),
        "legit_pct": round((1 - y.mean()) * 100, 2),
    }

    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler, meta
