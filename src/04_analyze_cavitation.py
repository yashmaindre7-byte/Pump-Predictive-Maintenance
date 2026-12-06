
from pathlib import Path
import sys
import re

import pandas as pd
import matplotlib.pyplot as plt

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RAW_DATA_FOLDER, RESULT_FOLDER
from src.data_utils import (
    find_txt_files,
    load_txt_file,
    calculate_features,
)


def get_speed(filename):
    """
    Extract speed from filename.

    Example:
    Cav_120_1.txt -> 120
    Cav_140.txt    -> 140
    """

    match = re.search(
        r"Cav_(\d+)",
        filename,
        re.IGNORECASE
    )

    if match:
        return int(match.group(1))

    return None


def analyze_file(file_path, window_size=1600):

    df = load_txt_file(file_path)

    speed = get_speed(file_path.name)

    records = []

    for start in range(
        0,
        len(df) - window_size + 1,
        window_size
    ):

        record = {
            "file": file_path.name,
            "speed": speed,
            "window": start // window_size + 1,
            "condition": "Cavitation",
        }

        for axis in ["X", "Y", "Z"]:

            signal = df[axis].iloc[
                start:start + window_size
            ].to_numpy()

            features = calculate_features(
                signal,
                axis
            )

            record.update(features)

        records.append(record)

    return records


def main():

    print("=" * 60)
    print("CAVITATION VIBRATION ANALYSIS")
    print("=" * 60)

    files = find_txt_files(RAW_DATA_FOLDER)

    if not files:
        print("No TXT files found.")
        return

    all_records = []

    for file in files:

        print("\nAnalyzing:", file.name)

        try:
            records = analyze_file(file)

            all_records.extend(records)

            print("Windows analyzed:", len(records))

        except Exception as error:
            print("Could not analyze file:")
            print(error)

    if not all_records:
        print("\nNo features were calculated.")
        return

    feature_table = pd.DataFrame(all_records)

    # Save detailed feature table
    RESULT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    feature_path = (
        RESULT_FOLDER / "cavitation_features.csv"
    )

    feature_table.to_csv(
        feature_path,
        index=False
    )

    print("\nFeature table saved:")
    print(feature_path)

    # Calculate average RMS for each file
    summary = (
        feature_table
        .groupby(["file", "speed"], as_index=False)
        .agg({
            "X_rms": "mean",
            "Y_rms": "mean",
            "Z_rms": "mean",
        })
    )

    summary_path = (
        RESULT_FOLDER / "cavitation_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    print("\nSummary saved:")
    print(summary_path)

    print("\nSummary table:")
    print(summary)

    # Plot RMS vibration by file
    plt.figure(figsize=(12, 6))

    plt.plot(
        summary["file"],
        summary["X_rms"],
        marker="o",
        label="X-axis RMS"
    )

    plt.plot(
        summary["file"],
        summary["Y_rms"],
        marker="o",
        label="Y-axis RMS"
    )

    plt.plot(
        summary["file"],
        summary["Z_rms"],
        marker="o",
        label="Z-axis RMS"
    )

    plt.xlabel("Cavitation Recording")
    plt.ylabel("RMS of Raw Vibration")
    plt.title("Cavitation Vibration RMS Comparison")

    plt.xticks(
        rotation=60,
        ha="right"
    )

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    graph_path = (
        RESULT_FOLDER / "cavitation_rms_comparison.png"
    )

    plt.savefig(
        graph_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nGraph saved:")
    print(graph_path)

    print("\nCavitation analysis completed.")


if __name__ == "__main__":
    main()
