import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

def evaluate_models(best_models, X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, feature_names, results_dir="results"):
    os.makedirs(results_dir, exist_ok=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = []
    cm_dict = {}

    for name, model in best_models.items():
        X_tr = X_train_scaled if name == "Logistic Regression" else X_train
        X_te = X_test_scaled if name == "Logistic Regression" else X_test

        y_pred = model.predict(X_te)
        cv_scores = cross_val_score(model, X_tr, y_train, cv=cv, scoring="f1", n_jobs=-1)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()

        results.append({
            "Model": name,
            "Accuracy": f"{acc:.4f}",
            "Precision": f"{prec:.4f}",
            "Recall": f"{rec:.4f}",
            "F1": f"{f1:.4f}",
            "CV F1 (mean +/- std)": f"{cv_mean:.4f} +/- {cv_std:.4f}",
            "f1_raw": f1
        })

        cm = confusion_matrix(y_test, y_pred)
        cm_dict[name] = cm

        print(f"\n=== {name} ===")
        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall   : {rec:.4f}")
        print(f"F1-score : {f1:.4f}")
        print(f"5-Fold CV F1: {cv_mean:.4f} +/- {cv_std:.4f}")

    results_df = pd.DataFrame(results)
    results_df.drop(columns=["f1_raw"]).to_csv(os.path.join(results_dir, "model_comparison.csv"), index=False)

    # Figure 1: Class Distribution & Top Feature Correlation Heatmap
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    y_full = pd.concat([y_train, y_test])
    sns.countplot(x=y_full.map({0: "Legitimate (0)", 1: "Phishing (1)"}), ax=axes[0], palette="viridis")
    axes[0].set_title("Class Distribution")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Count")

    df_corr = pd.DataFrame(X_train, columns=feature_names)
    df_corr["target"] = y_train.values
    top_corr_cols = df_corr.corr()["target"].abs().sort_values(ascending=False).head(11).index
    sns.heatmap(df_corr[top_corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=axes[1], cbar=False)
    axes[1].set_title("Top-10 Correlated Features Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "figure1_eda_correlation.png"), dpi=300)
    plt.close()

    # Confusion Matrices Plot (All 3 Models)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, cm) in zip(axes, cm_dict.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Legitimate", "Phishing"], yticklabels=["Legitimate", "Phishing"])
        ax.set_title(f"{name} CM")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "confusion_matrices.png"), dpi=300)
    plt.close()

    # Figure 2: Top 10 Feature Importance from Best Tree Model
    best_row = results_df.sort_values(by="f1_raw", ascending=False).iloc[0]
    best_name = best_row["Model"]
    tree_model = best_models[best_name] if best_name != "Logistic Regression" else best_models["Random Forest"]
    tree_label = best_name if best_name != "Logistic Regression" else "Random Forest"

    importances = pd.Series(tree_model.feature_importances_, index=feature_names).sort_values(ascending=False).head(10)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances.values, y=importances.index, palette="magma")
    plt.title(f"Top 10 Most Important Features ({tree_label})")
    plt.xlabel("Feature Importance Score")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "figure2_feature_importance.png"), dpi=300)
    plt.close()

    # Sample individual predictions
    print("\n=== Sample URL Predictions ===")
    sample_indices = X_test.index[:3]
    best_estimator = best_models[best_name]
    X_sample = X_test_scaled[:3] if best_name == "Logistic Regression" else X_test.iloc[:3]
    preds = best_estimator.predict(X_sample)
    probs = best_estimator.predict_proba(X_sample)

    for idx, pred, prob in zip(sample_indices, preds, probs):
        label_str = "Phishing" if pred == 1 else "Legitimate"
        conf = prob[pred] * 100
        print(f"Sample Row {idx} -> Predicted: {label_str} (Confidence: {conf:.2f}%)")

    return results_df, cm_dict, best_name
