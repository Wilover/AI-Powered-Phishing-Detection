import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

def train_and_tune(X_train, X_train_scaled, y_train, model_dir="results/models"):
    os.makedirs(model_dir, exist_ok=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    configs = {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=1000, random_state=42),
            "params": {"C": [0.1, 1.0, 10.0], "solver": ["lbfgs", "liblinear"]},
            "X": X_train_scaled
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(random_state=42, n_jobs=-1),
            "params": {"n_estimators": [100, 200], "max_depth": [None, 15, 25]},
            "X": X_train
        },
        "Gradient Boosting": {
            "estimator": GradientBoostingClassifier(random_state=42),
            "params": {"learning_rate": [0.05, 0.1], "n_estimators": [100, 200], "max_depth": [3, 5]},
            "X": X_train
        }
    }

    best_models = {}
    tuning_summary = []

    for name, cfg in configs.items():
        print(f"Tuning {name}...")
        grid = GridSearchCV(
            estimator=cfg["estimator"],
            param_grid=cfg["params"],
            scoring="f1",
            cv=cv,
            n_jobs=-1
        )
        grid.fit(cfg["X"], y_train)
        best_models[name] = grid.best_estimator_

        tuning_summary.append({
            "Model": name,
            "Parameters Tried": str(cfg["params"]),
            "Best Parameters": str(grid.best_params_),
            "Best CV F1": round(grid.best_score_, 4)
        })

        safe_name = name.lower().replace(" ", "_")
        joblib.dump(grid.best_estimator_, os.path.join(model_dir, f"{safe_name}.joblib"))

    return best_models, tuning_summary
