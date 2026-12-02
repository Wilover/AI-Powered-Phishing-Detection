import glob
from preprocess import load_and_preprocess
from train_models import train_and_tune
from evaluate import evaluate_models

def main():
    csv_files = [f for f in glob.glob("data/*.csv") if not f.endswith("clean_data.csv")]
    if not csv_files:
        raise FileNotFoundError("No dataset CSV found in data/. Place your dataset CSV inside data/ first.")

    dataset_path = csv_files[0]
    print(f"Using dataset: {dataset_path}")

    X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler, meta = load_and_preprocess(dataset_path)
    print(f"Dataset Metadata: {meta}")

    best_models, tuning_summary = train_and_tune(X_train, X_train_scaled, y_train)
    print("\n=== Hyperparameter Tuning Summary ===")
    for item in tuning_summary:
        print(item)

    results_df, cm_dict, best_name = evaluate_models(
        best_models, X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, meta["feature_names"]
    )
    print(f"\nPipeline complete! Best model: {best_name}. Check 'results/' for figures and tables.")

if __name__ == "__main__":
    main()
