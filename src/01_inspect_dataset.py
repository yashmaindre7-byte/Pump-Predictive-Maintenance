
from pathlib import Path
import sys
import pandas as pd

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RAW_DATA_FOLDER
from src.data_utils import (
    find_txt_files,
    load_txt_file,
    infer_label_from_path,
)


def main():

    print("=" * 60)
    print("CENTRIFUGAL PUMP DATASET INSPECTION")
    print("=" * 60)

    print("\nDataset folder:")
    print(RAW_DATA_FOLDER)

    files = find_txt_files(RAW_DATA_FOLDER)

    print("\nTotal TXT files found:", len(files))

    if not files:
        print("No TXT files found.")
        return

    summary = []

    for file in files:

        print("\n" + "-" * 50)
        print("File:", file.name)

        label = infer_label_from_path(file)

        print("Detected condition:", label)

        try:
            df = load_txt_file(file)

            print("Rows:", len(df))
            print("Columns:", df.columns.tolist())

            print("\nFirst 5 readings:")
            print(df.head())

            print("\nMean readings:")
            print(df.mean())

            summary.append({
                "file": file.name,
                "condition": label,
                "rows": len(df),
            })

        except Exception as error:
            print("Error:", error)

    summary_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "dataset_summary.csv"
    )

    summary_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(summary).to_csv(
        summary_path,
        index=False
    )

    print("\nDataset summary saved:")
    print(summary_path)

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
