
from pathlib import Path
import sys
import warnings

import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    RAW_DATA_FOLDER,
    FEATURES_PATH,
    MODEL_PATH,
    GRAPH_FOLDER,
    REPORT_FOLDER,
    WINDOW_SIZE,
    RANDOM_STATE,
    TEST_SIZE,
)

from src.data_utils import (
    find_txt_files,
    process_file,
)


def create_feature_table():

    files = find_txt_files(RAW_DATA_FOLDER)

    if not files:
        raise FileNotFoundError(
            f"No TXT files found in {RAW_DATA_FOLDER}"
        )

    all_records = []

    print("\nTXT files found:", len(files))

    for file in files:

        print("\nProcessing:", file.name)

        try:
            records = process_file(
                file,
                window_size=WINDOW_SIZE
            )

            all_records.extend(records)

            print("Windows created:", len(records))

        except Exception as error:
            warnings.warn(
                f"Skipping {file.name}: {error}"
            )

    if not all_records:
        raise ValueError(
            "No feature records were created. "
            "Check filenames and dataset format."
        )

    feature_table = pd.DataFrame(all_records)

    feature_table.to_csv(
        FEATURES_PATH,
        index=False
    )

    print("\nFeature table saved:")
    print(FEATURES_PATH)

    return feature_table


def split_by_file(X, y, groups):

    splitter = GroupShuffleSplit(
        n_splits=100,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    all_classes = set(y.unique())

    for train_indices, test_indices in splitter.split(
        X,
        y,
        groups=groups
    ):

        train_classes = set(
            y.iloc[train_indices].unique()
        )

        if train_classes == all_classes:
            return train_indices, test_indices

    raise ValueError(
        "Could not split the data while keeping all "
        "classes in training. More recording files "
        "may be required for each condition."
    )


def main():

    print("=" * 60)
    print("PUMP FAULT CLASSIFICATION")
    print("=" * 60)

    feature_table = create_feature_table()

    print("\nTotal feature windows:")
    print(len(feature_table))

    print("\nCondition counts:")
    print(feature_table["label"].value_counts())

    feature_columns = [
        column
        for column in feature_table.columns
        if column not in [
            "label",
            "source_file",
            "window_start",
        ]
    ]

    X = feature_table[feature_columns]
    y = feature_table["label"]
    groups = feature_table["source_file"]

    valid_rows = X.notna().all(axis=1)

    X = X.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].reset_index(drop=True)
    groups = groups.loc[valid_rows].reset_index(drop=True)

    if y.nunique() < 2:
        raise ValueError(
            "At least two condition classes are required."
        )

    print("\nDetected classes:")
    print(sorted(y.unique()))

    train_indices, test_indices = split_by_file(
        X,
        y,
        groups
    )

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    print("\nTraining windows:", len(X_train))
    print("Testing windows:", len(X_test))

    print("\nTraining files:")
    print(groups.iloc[train_indices].nunique())

    print("\nTesting files:")
    print(groups.iloc[test_indices].nunique())

    print("\nTraining classes:")
    print(y_train.value_counts())

    print("\nTesting classes:")
    print(y_test.value_counts())

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )

    print("\nTraining Random Forest...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    print(f"\nAccuracy: {accuracy * 100:.2f}%")

    labels = sorted(y.unique())

    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        zero_division=0,
    )

    print("\nClassification Report:")
    print(report)

    report_path = (
        REPORT_FOLDER / "classification_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            f"Accuracy: {accuracy * 100:.2f}%\n\n"
        )

        file.write(report)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels,
    )

    display.plot(
        xticks_rotation=45,
        values_format="d",
    )

    plt.title("Pump Fault Classification")
    plt.tight_layout()

    confusion_path = (
        GRAPH_FOLDER / "confusion_matrix.png"
    )

    plt.savefig(
        confusion_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    importance = pd.DataFrame({
        "feature": feature_columns,
        "importance": model.feature_importances_,
    })

    importance = importance.sort_values(
        "importance",
        ascending=False,
    )

    importance_path = (
        GRAPH_FOLDER / "feature_importance.png"
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        importance["feature"].head(15),
        importance["importance"].head(15),
    )

    plt.xlabel("Feature Importance")
    plt.ylabel("Vibration Feature")
    plt.title("Important Pump Vibration Features")

    plt.gca().invert_yaxis()

    plt.tight_layout()

    plt.savefig(
        importance_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    model_package = {
        "model": model,
        "feature_columns": feature_columns,
        "labels": labels,
        "window_size": WINDOW_SIZE,
    }

    joblib.dump(
        model_package,
        MODEL_PATH
    )

    print("\nModel saved:")
    print(MODEL_PATH)

    print("\nConfusion matrix saved:")
    print(confusion_path)

    print("\nFeature importance saved:")
    print(importance_path)

    print("\nClassification report saved:")
    print(report_path)

    print("\nTraining completed.")


if __name__ == "__main__":
    main()
