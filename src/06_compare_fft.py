
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FOLDER = PROJECT_ROOT / "data" / "raw" / "reference_dataset"
OUTPUT_FOLDER = PROJECT_ROOT / "results" / "graphs"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_FOLDER.glob("Cav*.txt"))

plt.figure(figsize=(12, 7))

for file_path in files:

    data = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        comment="#"
    )

    signal = data.iloc[:, 2].to_numpy(dtype=float)

    signal = signal - np.mean(signal)

    window = np.hanning(len(signal))
    windowed_signal = signal * window

    fft_values = np.fft.rfft(windowed_signal)
    magnitude = np.abs(fft_values)

    frequency = np.fft.rfftfreq(
        len(signal),
        d=1
    )

    plt.plot(
        frequency,
        magnitude,
        label=file_path.stem,
        linewidth=1
    )

plt.title("Z-Axis FFT Comparison - Cavitation Dataset")
plt.xlabel("Normalized Frequency (cycles/sample)")
plt.ylabel("FFT Magnitude")

plt.grid(True)
plt.legend(fontsize=8, ncol=2)
plt.tight_layout()

save_path = OUTPUT_FOLDER / "all_cavitation_fft_comparison.png"

plt.savefig(save_path, dpi=300)
plt.show()

print("\nComparison graph saved:")
print(save_path)
