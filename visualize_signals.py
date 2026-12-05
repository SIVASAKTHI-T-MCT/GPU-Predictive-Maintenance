
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

DATA_DIR = Path("data")

recordings = {
    97: "Healthy Bearing",
    105: "Inner Race Fault",
    118: "Ball Fault",
    130: "Outer Race Fault"
}

NUM_SAMPLES = 4096


def load_signal(file_id):

    path = DATA_DIR / f"{file_id}.mat"

    data = loadmat(path)

    key = f"X{file_id:03d}_DE_time"

    signal = data[key].flatten()

    return signal.astype(np.float32)


fig, axes = plt.subplots(4, 1, figsize=(12, 10))

colors = ["green", "red", "orange", "blue"]

for ax, (file_id, condition), color in zip(
        axes, recordings.items(), colors):

    signal = load_signal(file_id)

    mean = np.mean(signal)
    rms = np.sqrt(np.mean(signal ** 2))
    std = np.std(signal)
    peak = np.max(np.abs(signal))

    print("\nCondition:", condition)
    print("File:", file_id)
    print("Total samples:", len(signal))
    print("Data type:", signal.dtype)
    print("Mean:", mean)
    print("RMS:", rms)
    print("Standard deviation:", std)
    print("Peak amplitude:", peak)

    ax.plot(
        signal[:NUM_SAMPLES],
        color=color,
        linewidth=0.7
    )

    ax.set_title(condition)
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Acceleration")
    ax.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig("vibration_comparison.png", dpi=200)

plt.show()
