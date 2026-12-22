"""
Week 4 Capstone: Heart Disease Prediction
Educational demonstration only; not for medical use.
"""

from pathlib import Path
import urllib.request
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    RocCurveDisplay,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

for directory in (DATA_DIR, MODEL_DIR, OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

DATA_FILE = DATA_DIR / "heart.csv"
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"
]


def load_dataset():
    """Load the local dataset or download the official UCI Cleveland file."""
    if not DATA_FILE.exists():
        print("Downloading the UCI Cleveland Heart Disease dataset...")
        try:
            urllib.request.urlretrieve(DATA_URL, DATA_FILE)
        except Exception as exc:
            raise RuntimeError(
                "Dataset download failed. Check your internet connection "
                "and run the program again."
            ) from exc

    df = pd.read_csv(
        DATA_FILE,
        header=None,
        names=COLUMNS,
        na_values="?",
        skipinitialspace=True,
    )
    df = df.dropna(subset=["num"]).copy()
    df["target"] = (pd.to_numeric(df["num"]) > 0).astype(int)
    df = df.drop(columns=["num"])
    for column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def make_pipeline(model):
    """Impute missing numeric values, scale features, then fit a classifier."""
    preprocessing = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", model),
        ]
    )


def main():
    print("=" * 60)
    print("WEEK 4: HEART DISEASE PREDICTION")
    print("=" * 60)

    df = load_dataset()
    print(f"\nDataset shape: {df.shape}")
    print("\nMissing values before preprocessing:")
    print(df.isnull().sum())

    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "Logistic Regression": make_pipeline(
            LogisticRegression(max_iter=2000, random_state=42)
        ),
        "Decision Tree": make_pipeline(
            DecisionTreeClassifier(random_state=42, class_weight="balanced")
        ),
    }

    results = []
    fitted_models = {}

    print("\n--- Cross-validation and test evaluation ---")
    for name, pipeline in models.items():
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="accuracy"
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)

        results.append(
            {
                "Model": name,
                "CV Accuracy": cv_scores.mean(),
                "Test Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
            }
        )
        fitted_models[name] = pipeline

        print(f"\n{name}")
        print(f"Cross-validation accuracy: {cv_scores.mean():.3f} "
              f"(+/- {cv_scores.std():.3f})")
        print(f"Test accuracy: {accuracy:.3f}")
        print(f"Precision: {precision:.3f}")
        print(f"Recall: {recall:.3f}")

    # Week 4 practice task: tune an SVM classifier using GridSearchCV.
    print("\n--- GridSearchCV for SVM ---")
    svm_pipeline = make_pipeline(SVC())
    parameter_grid = {
        "classifier__C": [0.1, 1, 10],
        "classifier__kernel": ["linear", "rbf"],
        "classifier__gamma": ["scale", "auto"],
    }
    grid_search = GridSearchCV(
        svm_pipeline,
        parameter_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)
    best_svm = grid_search.best_estimator_
    svm_predictions = best_svm.predict(X_test)
    svm_accuracy = accuracy_score(y_test, svm_predictions)
    svm_precision = precision_score(y_test, svm_predictions, zero_division=0)
    svm_recall = recall_score(y_test, svm_predictions, zero_division=0)

    print(f"Best SVM parameters: {grid_search.best_params_}")
    print(f"Best SVM CV accuracy: {grid_search.best_score_:.3f}")
    print(f"SVM test accuracy: {svm_accuracy:.3f}")
    print(f"SVM precision: {svm_precision:.3f}")
    print(f"SVM recall: {svm_recall:.3f}")

    results.append(
        {
            "Model": "Tuned SVM",
            "CV Accuracy": grid_search.best_score_,
            "Test Accuracy": svm_accuracy,
            "Precision": svm_precision,
            "Recall": svm_recall,
        }
    )
    fitted_models["Tuned SVM"] = best_svm

    results_df = pd.DataFrame(results)
    print("\n--- Model comparison ---")
    print(results_df.to_string(index=False))

    # Select the highest cross-validation accuracy, not the test score.
    selected_name = max(results, key=lambda item: item["CV Accuracy"])["Model"]
    best_model = fitted_models[selected_name]
    print(f"\nSelected model based on CV accuracy: {selected_name}")

    # Save model and reload it.
    model_path = MODEL_DIR / "best_heart_disease_model.joblib"
    joblib.dump(best_model, model_path)
    loaded_model = joblib.load(model_path)
    print(f"Model saved and reloaded: {model_path}")

    final_predictions = loaded_model.predict(X_test)
    print("\nClassification report:")
    print(classification_report(y_test, final_predictions, zero_division=0))

    # Confusion matrix.
    cm = confusion_matrix(y_test, final_predictions)
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No disease", "Disease present"],
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix – {selected_name}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # ROC curve. All included models support probability estimates.
    if hasattr(loaded_model, "predict_proba"):
        probabilities = loaded_model.predict_proba(X_test)[:, 1]
    else:
        probabilities = loaded_model.decision_function(X_test)
    auc = roc_auc_score(y_test, probabilities)

    RocCurveDisplay.from_predictions(y_test, probabilities)
    plt.title(f"ROC Curve – {selected_name} (AUC = {auc:.3f})")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=150)
    plt.close()

    # Model comparison chart.
    plot_df = results_df.set_index("Model")[
        ["CV Accuracy", "Test Accuracy"]
    ]
    plot_df.plot(kind="bar", ylim=(0, 1), figsize=(9, 5))
    plt.ylabel("Accuracy")
    plt.title("Heart Disease Model Comparison")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=150)
    plt.close()

    # Demonstrate prediction on one held-out record.
    sample = X_test.iloc[[0]]
    sample_prediction = loaded_model.predict(sample)[0]
    label = "Disease present" if sample_prediction == 1 else "No disease"
    print("\nExample prediction on one test record:")
    print(f"Predicted class: {label}")

    print("\nCompleted successfully.")
    print(f"Charts saved in: {OUTPUT_DIR}")
    print("Reminder: this is an educational model, not a medical diagnosis.")


if __name__ == "__main__":
    main()
