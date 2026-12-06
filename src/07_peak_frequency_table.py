
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FOLDER = PROJECT_ROOT / "data" / "raw" / "reference_dataset"
OUTPUT_FOLDER = PROJECT_ROOT / "results"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_FOLDER.glob("Cav*.txt"))

results = []

for file_path in files:

    data = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        comment="#"
    )

    data = data.iloc[:, :3]
    data.columns = ["X", "Y", "Z"]

    row = {"File": file_path.name}

    for axis in ["X", "Y", "Z"]:

        signal = data[axis].to_numpy(dtype=float)

        signal = signal - np.mean(signal)

        window = np.hanning(len(signal))
        windowed_signal = signal * window

        fft_values = np.fft.rfft(windowed_signal)
        magnitude = np.abs(fft_values)

        frequency = np.fft.rfftfreq(
            len(signal),
            d=1
        )

        # Ignore zero frequency
        magnitude[0] = 0

        peak_index = np.argmax(magnitude)

        row[f"{axis}_Peak_Normalized_Frequency"] = (
            frequency[peak_index]
        )

        row[f"{axis}_Peak_FFT_Magnitude"] = (
            magnitude[peak_index]
        )

    results.append(row)

df = pd.DataFrame(results)

save_path = OUTPUT_FOLDER / "peak_frequency_table.csv"

df.to_csv(save_path, index=False)

print("\nPeak frequency table:")
print(df.to_string(index=False))

print("\nTable saved successfully:")
print(save_path)
