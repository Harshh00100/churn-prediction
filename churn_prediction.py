"""Train and evaluate customer churn classifiers."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


RANDOM_STATE = 44
TARGET = "Churn"
CUSTOMER_ID = "CustomerID"
DATASET = Path(__file__).resolve().parent / "customer_churn_dataset-testing-master.csv"


def create_models() -> dict[str, object]:
    """Return the candidate classifiers compared by cross-validation."""
    return {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "AdaBoost": AdaBoostClassifier(random_state=RANDOM_STATE),
    }


def make_pipeline(
    classifier: object,
    feature_names: list[str],
    categorical_features: list[str],
) -> Pipeline:
    """Build preprocessing and resampling into the estimator to prevent leakage."""
    numeric_features = [
        column for column in feature_names if column not in categorical_features
    ]
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                SklearnPipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "categorical",
                SklearnPipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )
    categorical_indices = [
        feature_names.index(column) for column in categorical_features
    ]
    return Pipeline(
        steps=[
            (
                "smote",
                SMOTENC(
                    categorical_features=categorical_indices,
                    random_state=RANDOM_STATE,
                ),
            ),
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Check the input schema and normalize the binary target."""
    required_features = {
        "Age",
        "Gender",
        "Tenure",
        "Usage Frequency",
        "Support Calls",
        "Payment Delay",
        "Subscription Type",
        "Contract Length",
        "Total Spend",
        "Last Interaction",
    }
    missing_columns = (required_features | {TARGET}) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")
    if df[TARGET].isna().any():
        raise ValueError(f"Target column {TARGET!r} contains missing values.")

    labels = df[TARGET]
    if labels.dtype == "object":
        labels = labels.astype(str).str.strip().str.lower().map(
            {"yes": 1, "no": 0, "1": 1, "0": 0}
        )
    else:
        labels = pd.to_numeric(labels, errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError(f"Column {TARGET!r} must contain only 0/1 or Yes/No labels.")

    validated = df.copy()
    validated[TARGET] = labels.astype(int)
    return validated


def show_exploratory_plots(df: pd.DataFrame) -> None:
    """Display the distributions and correlations explored in the notebook."""
    for column in ("Tenure", "Total Spend"):
        plt.figure(figsize=(5, 3))
        sns.histplot(df[column], bins=30, kde=True)
        plt.title(f"Histogram of {column}")
        plt.axvline(
            df[column].mean(),
            color="red",
            linestyle="dashed",
            linewidth=2,
            label=f"Mean: {df[column].mean():.2f}",
        )
        plt.axvline(
            df[column].median(),
            color="green",
            linestyle="dashed",
            linewidth=2,
            label=f"Median: {df[column].median():.2f}",
        )
        plt.legend()
        plt.tight_layout()
        plt.show()

    for column in ("Tenure", "Total Spend"):
        plt.figure(figsize=(5, 3))
        sns.boxplot(x=df[column])
        plt.title(f"Boxplot of {column}")
        plt.xlabel(column)
        plt.tight_layout()
        plt.show()

    correlation_columns = ["Tenure", "Total Spend", "Usage Frequency"]
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        df[correlation_columns].corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
    )
    plt.title("Feature Correlations")
    plt.tight_layout()
    plt.show()


def parse_args() -> argparse.Namespace:
    models = create_models()
    parser = argparse.ArgumentParser(
        description="Compare classifiers and train a customer churn model."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATASET,
        help="Path to the customer churn CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "customer_churn_model.pkl",
        help="Path for the trained model artifact.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=3,
        help="Number of stratified cross-validation folds (default: 3).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(models),
        default=list(models),
        help="Candidate models to compare; by default all available models are used.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip the exploratory plots.",
    )
    args = parser.parse_args()
    if args.cv_folds < 2:
        parser.error("--cv-folds must be at least 2.")
    return args


def main() -> None:
    args = parse_args()
    df = validate_dataset(pd.read_csv(args.data))
    print(f"Dataset shape: {df.shape}")
    print("\nFirst five rows:")
    print(df.head())
    print("\nLast five rows:")
    print(df.tail())
    print("\nDataset schema:")
    df.info()
    print("Churn counts:")
    print(df[TARGET].value_counts().sort_index().rename(index={0: "No", 1: "Yes"}))

    if not args.no_plots:
        show_exploratory_plots(df)

    feature_names = [column for column in df.columns if column not in {TARGET, CUSTOMER_ID}]
    categorical_features = df[feature_names].select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    X = df[feature_names]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    candidate_models = create_models()
    scores: dict[str, float] = {}
    fitted_pipelines: dict[str, Pipeline] = {}
    for model_name in args.models:
        pipeline = make_pipeline(
            candidate_models[model_name], feature_names, categorical_features
        )
        print(f"\nTraining and cross-validating {model_name}...")
        fold_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=args.cv_folds,
            scoring="accuracy",
            n_jobs=1,
        )
        scores[model_name] = float(fold_scores.mean())
        fitted_pipelines[model_name] = pipeline
        print(
            f"{model_name} accuracy: {scores[model_name]:.4f} "
            f"(fold scores: {fold_scores.round(4).tolist()})"
        )

    print("\nCross-validation comparison (highest accuracy first):")
    for name, score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
        print(f"  {name}: {score:.4f}")

    best_name = max(scores, key=scores.get)
    best_pipeline = fitted_pipelines[best_name]
    print(f"\nSelected model: {best_name}")
    best_pipeline.fit(X_train, y_train)

    predictions = best_pipeline.predict(X_test)
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))
    print("Classification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": best_pipeline,
        "model_name": best_name,
        "features": feature_names,
    }
    joblib.dump(artifact, args.output)
    print(f"Saved trained model to: {args.output}")

    example_customer = {
        "Age": 22,
        "Gender": "Female",
        "Tenure": 25,
        "Usage Frequency": 14,
        "Support Calls": 4,
        "Payment Delay": 27,
        "Subscription Type": "Basic",
        "Contract Length": "Monthly",
        "Total Spend": 598,
        "Last Interaction": 9,
    }
    example = pd.DataFrame([example_customer], columns=feature_names)
    prediction = best_pipeline.predict(example)[0]
    print(f"Example prediction (1 = churn, 0 = no churn): {prediction}")
    if hasattr(best_pipeline, "predict_proba"):
        probabilities = best_pipeline.predict_proba(example)[0]
        print(
            "Example probabilities: "
            + ", ".join(
                f"class {label} = {probability:.3f}"
                for label, probability in zip(best_pipeline.classes_, probabilities)
            )
        )


if __name__ == "__main__":
    main()
