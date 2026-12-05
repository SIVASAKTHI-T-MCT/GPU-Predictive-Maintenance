
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.fft import rfft, rfftfreq
from scipy.signal import windows, find_peaks


DATA_DIR = Path("data")

# Confirmed 12 kHz fault recordings
FS = 12000

# Number of samples for each FFT
N = 16384

recordings = {
    105: "Inner Race Fault",
    118: "Ball Fault",
    130: "Outer Race Fault"
}


def load_signal(file_id):

    path = DATA_DIR / f"{file_id}.mat"

    data = loadmat(path)

    key = f"X{file_id:03d}_DE_time"

    return data[key].flatten().astype(np.float32)


def compute_fft(signal):

    # Select a fixed number of samples
    signal = signal[:N]

    # Remove DC offset
    signal = signal - np.mean(signal)

    # Apply Hann window
    window = windows.hann(len(signal))

    windowed_signal = signal * window

    # Calculate FFT
    spectrum = rfft(windowed_signal)

    # Calculate frequency axis
    frequencies = rfftfreq(len(signal), d=1 / FS)

    # Calculate one-sided amplitude spectrum
    magnitude = 2 * np.abs(spectrum) / np.sum(window)

    magnitude[0] /= 2

    if len(signal) % 2 == 0:
        magnitude[-1] /= 2

    return frequencies, magnitude


fig, axes = plt.subplots(
    3, 2,
    figsize=(14, 10)
)

colors = ["red", "orange", "blue"]

for row, (file_id, condition) in enumerate(
        recordings.items()):

    signal = load_signal(file_id)

    frequencies, magnitude = compute_fft(signal)

    color = colors[row]

    # Time-domain plot
    time = np.arange(4096) / FS

    axes[row, 0].plot(
        time,
        signal[:4096],
        color=color,
        linewidth=0.7
    )

    axes[row, 0].set_title(
        condition + " - Time Domain"
    )

    axes[row, 0].set_xlabel("Time (s)")
    axes[row, 0].set_ylabel("Acceleration")
    axes[row, 0].grid(True, alpha=0.3)

    # Frequency-domain plot
    axes[row, 1].plot(
        frequencies,
        magnitude,
        color=color,
        linewidth=0.8
    )

    axes[row, 1].set_title(
        condition + " - FFT Spectrum"
    )

    axes[row, 1].set_xlabel("Frequency (Hz)")
    axes[row, 1].set_ylabel("Magnitude")
    axes[row, 1].set_xlim(0, FS / 2)
    axes[row, 1].grid(True, alpha=0.3)

    # Identify strongest local frequency peaks
    peaks, _ = find_peaks(magnitude)

    strongest = peaks[
        np.argsort(magnitude[peaks])[-5:]
    ][::-1]

    print("\n" + "=" * 45)
    print("Condition:", condition)
    print("File:", file_id)
    print("Sampling rate:", FS, "Hz")
    print("FFT size:", N)
    print("Frequency resolution:", FS / N, "Hz")

    print("\nTop five frequency peaks:")

    for index in strongest:

        print(
            f"{frequencies[index]:.2f} Hz"
            f" | Magnitude: {magnitude[index]:.6f}"
        )


plt.tight_layout()

plt.savefig("fft_comparison.png", dpi=200)

plt.show()
