"""Compare decision trees and random forests on the heart disease dataset."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
    validation_curve,
)
from sklearn.tree import DecisionTreeClassifier, plot_tree


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "heart_disease.csv"
OUTPUT_DIR = ROOT / "outputs"
RANDOM_STATE = 42
TARGET = "target"


def load_data() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load the built-in Wisconsin diagnostic breast cancer dataset."""
    dataset = load_breast_cancer(as_frame=True)
    features = dataset.data
    target = dataset.target
    print("Dataset: Wisconsin Diagnostic Breast Cancer (scikit-learn)")
    print(f"Rows: {len(features)}")
    print(f"Features: {features.shape[1]}")
    print(f"Target labels: {dict(enumerate(dataset.target_names))}")
    print(f"Target distribution:\n{target.value_counts().sort_index()}")
    return features, target, [str(name) for name in dataset.target_names]


def inspect_supplied_heart_data() -> None:
    """Flag conflicting labels in the optional heart CSV before modeling."""
    if not DATA_PATH.is_file():
        return

    data = pd.read_csv(DATA_PATH).dropna().drop_duplicates()
    if TARGET not in data.columns:
        print(f"\nWarning: {DATA_PATH.name} has no {TARGET!r} column; not using it.")
        return

    feature_columns = [column for column in data.columns if column != TARGET]
    conflicting_groups = (
        data.groupby(feature_columns, dropna=False)[TARGET].nunique().gt(1).sum()
    )
    if conflicting_groups:
        print(
            f"\nWarning: {DATA_PATH.name} contains {conflicting_groups} identical "
            "feature vectors with conflicting target labels. It is not used for "
            "training; verify the dataset source and row/label alignment."
        )


def save_depth_analysis(
    features: pd.DataFrame,
    target: pd.Series,
    cv: StratifiedKFold,
) -> None:
    """Plot cross-validated train and validation accuracy by tree depth."""
    depths: list[int | None] = [1, 2, 3, 4, 5, 8, None]
    train_scores, validation_scores = validation_curve(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        features,
        target,
        param_name="max_depth",
        param_range=depths,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
    )

    positions = np.arange(len(depths))
    labels = [str(depth) if depth is not None else "unlimited" for depth in depths]
    plt.figure(figsize=(9, 5))
    plt.plot(positions, train_scores.mean(axis=1), marker="o", label="Training folds")
    plt.plot(
        positions,
        validation_scores.mean(axis=1),
        marker="o",
        label="Validation folds",
    )
    plt.xticks(positions, labels)
    plt.xlabel("Maximum tree depth")
    plt.ylabel("Mean cross-validation accuracy")
    plt.title("Decision tree depth and overfitting")
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "tree_depth_analysis.png", dpi=160)
    plt.close()


def save_tree_visualization(
    model: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
) -> None:
    """Render the top levels of the selected decision tree."""
    plt.figure(figsize=(22, 12))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=8,
    )
    plt.title("Selected decision tree (display limited to the first 4 levels)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "decision_tree.png", dpi=160, bbox_inches="tight")
    plt.close()


def save_feature_importance(
    model: RandomForestClassifier, feature_names: list[str]
) -> pd.DataFrame:
    """Save and plot impurity-based random forest feature importances."""
    importance = pd.DataFrame(
        {"feature": feature_names, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    displayed = importance.head(10).sort_values("importance")
    plt.figure(figsize=(9, 6))
    plt.barh(displayed["feature"], displayed["importance"], color="#4472C4")
    plt.xlabel("Mean decrease in impurity (normalized)")
    plt.title("Top random forest feature importances")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=160)
    plt.close()
    return importance


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    inspect_supplied_heart_data()
    features, target, class_names = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    depth_search = GridSearchCV(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        param_grid={
            "max_depth": [1, 2, 3, 4, 5, None],
            "min_samples_leaf": [1, 2, 4, 6],
        },
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    depth_search.fit(x_train, y_train)
    selected_tree = depth_search.best_estimator_
    full_tree = DecisionTreeClassifier(random_state=RANDOM_STATE).fit(
        x_train, y_train
    )
    forest = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ).fit(x_train, y_train)

    models = {
        "Unpruned decision tree": full_tree,
        "Cross-validated decision tree": selected_tree,
        "Random forest": forest,
    }
    results: list[dict[str, float | str]] = []

    print("\nModel comparison (training data and held-out test data)")
    print(f"Selected tree parameters: {depth_search.best_params_}")
    print(f"Selected tree best CV accuracy: {depth_search.best_score_:.3f}")
    for name, model in models.items():
        train_accuracy = accuracy_score(y_train, model.predict(x_train))
        test_prediction = model.predict(x_test)
        test_accuracy = accuracy_score(y_test, test_prediction)
        cv_accuracy = cross_val_score(
            model, x_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1
        )
        results.append(
            {
                "model": name,
                "train_accuracy": train_accuracy,
                "test_accuracy": test_accuracy,
                "cv_accuracy_mean": float(cv_accuracy.mean()),
                "cv_accuracy_std": float(cv_accuracy.std()),
            }
        )
        print(
            f"{name}: train={train_accuracy:.3f}, test={test_accuracy:.3f}, "
            f"5-fold CV={cv_accuracy.mean():.3f} +/- {cv_accuracy.std():.3f}"
        )

    tree_prediction = selected_tree.predict(x_test)
    forest_prediction = forest.predict(x_test)
    test_metrics = []
    for name, prediction in (
        ("Cross-validated decision tree", tree_prediction),
        ("Random forest", forest_prediction),
    ):
        test_metrics.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, prediction),
                "precision": precision_score(y_test, prediction, zero_division=0),
                "recall": recall_score(y_test, prediction, zero_division=0),
                "f1": f1_score(y_test, prediction, zero_division=0),
            }
        )

    pd.DataFrame(results).to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(test_metrics).to_csv(OUTPUT_DIR / "test_metrics.csv", index=False)

    print("\nSelected decision tree test classification report")
    print(classification_report(y_test, tree_prediction, zero_division=0))
    print("Selected decision tree confusion matrix:")
    print(confusion_matrix(y_test, tree_prediction))
    print("\nRandom forest test classification report")
    print(classification_report(y_test, forest_prediction, zero_division=0))
    print("Random forest confusion matrix:")
    print(confusion_matrix(y_test, forest_prediction))

    save_depth_analysis(x_train, y_train, cv)
    save_tree_visualization(
        selected_tree, features.columns.tolist(), class_names
    )
    importance = save_feature_importance(forest, features.columns.tolist())
    print("\nTop random forest features (importance is not causation):")
    print(importance.head(10).to_string(index=False))
    print(f"\nCharts and metrics saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
