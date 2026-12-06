
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# FIND TXT FILES
# --------------------------------------------------

def find_txt_files(folder):
    """Find all TXT files in the dataset folder."""

    folder = Path(folder)

    if not folder.exists():
        raise FileNotFoundError(
            f"Dataset folder does not exist: {folder}"
        )

    return sorted(
        file for file in folder.rglob("*")
        if file.is_file() and file.suffix.lower() == ".txt"
    )


# --------------------------------------------------
# READ TXT FILE
# --------------------------------------------------

def load_txt_file(file_path):
    """
    Read a TXT file containing three numeric columns.

    Expected format:
    X    Y    Z
    -8969 -351 3985
    -6836 -371 -1839
    """

    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        comment="#"
    )

    # Convert all values to numeric
    df = df.apply(pd.to_numeric, errors="coerce")

    # Remove completely empty columns and rows
    df = df.dropna(axis=1, how="all")
    df = df.dropna(axis=0, how="any")

    if df.empty:
        raise ValueError(
            f"No numeric data found in {file_path}"
        )

    if df.shape[1] != 3:
        raise ValueError(
            f"Expected 3 columns, found {df.shape[1]} "
            f"in {file_path}"
        )

    df.columns = ["X", "Y", "Z"]

    return df


# --------------------------------------------------
# IDENTIFY CONDITION FROM FILE NAME
# --------------------------------------------------

def infer_label_from_path(file_path):
    """
    Identify condition from the file name.

    Examples:
    Cav_120.txt       -> Cavitation
    Cav_120_1.txt     -> Cavitation
    Healthy_120.txt  -> Healthy
    """

    filename = Path(file_path).stem.lower()

    # Remove separators for matching
    normalized = (
        filename
        .replace("-", "")
        .replace("_", "")
        .replace(" ", "")
    )

    label_mapping = {
        "cav": "Cavitation",
        "cavitation": "Cavitation",

        "healthy": "Healthy",
        "normal": "Healthy",

        "lowflow": "Low Flow",
        "lowflowrate": "Low Flow",

        "majordefect": "Major Defect",
        "majorfault": "Major Defect",

        "minordefect": "Minor Defect",
        "minorfault": "Minor Defect",

        "crack": "Crack",
        "cracked": "Crack",
    }

    # Match the beginning of the filename
    for keyword, label in label_mapping.items():
        if normalized.startswith(keyword):
            return label

    # Unknown condition: do not guess
    return None


# --------------------------------------------------
# CALCULATE VIBRATION FEATURES
# --------------------------------------------------

def calculate_features(signal, axis_name):
    """Calculate time-domain features."""

    signal = np.asarray(signal, dtype=float)

    signal = signal[np.isfinite(signal)]

    if len(signal) == 0:
        raise ValueError("Signal contains no valid values")

    mean_value = np.mean(signal)

    standard_deviation = np.std(signal)

    rms_value = np.sqrt(
        np.mean(signal ** 2)
    )

    maximum = np.max(signal)

    minimum = np.min(signal)

    peak_to_peak = maximum - minimum

    absolute_peak = np.max(
        np.abs(signal)
    )

    if rms_value > 0:
        crest_factor = absolute_peak / rms_value
    else:
        crest_factor = 0.0

    return {
        f"{axis_name}_mean": mean_value,
        f"{axis_name}_std": standard_deviation,
        f"{axis_name}_rms": rms_value,
        f"{axis_name}_max": maximum,
        f"{axis_name}_min": minimum,
        f"{axis_name}_peak_to_peak": peak_to_peak,
        f"{axis_name}_crest_factor": crest_factor,
    }


# --------------------------------------------------
# PROCESS ONE TXT FILE
# --------------------------------------------------

def process_file(file_path, window_size=1600):
    """
    Convert one TXT vibration file into feature records.
    """

    df = load_txt_file(file_path)

    label = infer_label_from_path(file_path)

    if label is None:
        raise ValueError(
            "Unknown condition in filename. "
            "Please add its condition mapping in "
            "infer_label_from_path(). "
            f"File: {file_path}"
        )

    total_samples = len(df)

    if total_samples < window_size:
        raise ValueError(
            f"File has only {total_samples} samples. "
            f"Window size is {window_size}."
        )

    records = []

    # Non-overlapping windows
    for start in range(
        0,
        total_samples - window_size + 1,
        window_size
    ):

        record = {
            "label": label,
            "source_file": str(file_path),
            "window_start": start,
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


# --------------------------------------------------
# EXTRACT FEATURES FROM A NEW FILE
# --------------------------------------------------

def extract_features_from_file(
    file_path,
    window_size=1600
):
    """
    Extract features from a new vibration TXT file.
    """

    df = load_txt_file(file_path)

    total_samples = len(df)

    if total_samples < window_size:
        raise ValueError(
            f"File contains {total_samples} samples, "
            f"but {window_size} are required per window."
        )

    records = []

    for start in range(
        0,
        total_samples - window_size + 1,
        window_size
    ):

        record = {}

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

    return pd.DataFrame(records)
