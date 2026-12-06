
from pathlib import Path
import sys

import pandas as pd
import joblib

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODEL_PATH, RESULT_FOLDER
from src.data_utils import extract_features_from_file


def main():

    print("=" * 60)
    print("PUMP CONDITION PREDICTION")
    print("=" * 60)

    if not MODEL_PATH.exists():
        print("\nTrained model not found.")
        print("Run 02_train_classifier.py first.")
        return

    model_package = joblib.load(MODEL_PATH)

    model = model_package["model"]
    feature_columns = model_package["feature_columns"]
    window_size = model_package["window_size"]

    print("\nEnter the TXT vibration file path.")

    file_path = input(
        "\nTXT file path: "
    ).strip().strip('"')

    file_path = Path(file_path)

    if not file_path.exists():
        print("\nFile not found:")
        print(file_path)
        return

    try:
        features = extract_features_from_file(
            file_path,
            window_size=window_size,
        )

    except Exception as error:
        print("\nCould not process the file:")
        print(error)
        return

    # Ensure features match training columns
    for column in feature_columns:
        if column not in features.columns:
            features[column] = 0.0

    features = features[feature_columns]

    predictions = model.predict(features)

    results = pd.DataFrame({
        "window_number": range(
            1,
            len(predictions) + 1
        ),
        "predicted_condition": predictions,
    })

    RESULT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        RESULT_FOLDER / "prediction_results.csv"
    )

    results.to_csv(
        output_file,
        index=False
    )

    print("\nPredictions:")
    print(results.head(20))

    print("\nCondition summary:")
    print(
        results["predicted_condition"]
        .value_counts()
    )

    print("\nResults saved:")
    print(output_file)

    print("\nPrediction completed.")


if __name__ == "__main__":
    main()
