
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FOLDER = PROJECT_ROOT / "data" / "raw" / "reference_dataset"
OUTPUT_FOLDER = PROJECT_ROOT / "results" / "graphs"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_FOLDER.glob("Cav*.txt"))

for file_path in files:

    data = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        comment="#"
    )

    data = data.iloc[:, :3]
    data.columns = ["X", "Y", "Z"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 9))

    for axis, ax in zip(["X", "Y", "Z"], axes):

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

        ax.plot(frequency, magnitude)
        ax.set_title(f"{axis}-Axis Vibration Spectrum")
        ax.set_xlabel("Normalized Frequency (cycles/sample)")
        ax.set_ylabel("FFT Magnitude")
        ax.grid(True)

    fig.suptitle(f"Cavitation FFT - {file_path.name}")
    plt.tight_layout()

    save_path = OUTPUT_FOLDER / f"{file_path.stem}_fft.png"

    plt.savefig(save_path, dpi=300)
    plt.close(fig)

    print(f"Saved: {save_path.name}")

print("\nAll FFT graphs generated successfully!")
