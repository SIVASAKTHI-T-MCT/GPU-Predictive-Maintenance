
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from scipy.signal import hilbert, find_peaks
from scipy.signal.windows import hann
from scipy.fft import rfft, rfftfreq


DATA_DIR = Path("data")

FS = 12000
N = 65536

LOWCUT = 2000
HIGHCUT = 5000

recordings = {
    105: "Inner Race Fault",
    118: "Ball Fault",
    130: "Outer Race Fault"
}


def load_signal(file_id):

    data = loadmat(DATA_DIR / f"{file_id}.mat")

    key = f"X{file_id:03d}_DE_time"

    return data[key].flatten().astype(np.float32)


def bandpass_filter(signal):

    sos = butter(
        4,
        [LOWCUT, HIGHCUT],
        btype="bandpass",
        fs=FS,
        output="sos"
    )

    return sosfiltfilt(sos, signal)


def envelope_analysis(signal):

    signal = signal[:N]

    filtered = bandpass_filter(signal)

    analytic_signal = hilbert(filtered)

    envelope = np.abs(analytic_signal)

    envelope = envelope - np.mean(envelope)

    window = hann(len(envelope))

    spectrum = rfft(envelope * window)

    frequencies = rfftfreq(
        len(envelope),
        d=1 / FS
    )

    magnitude = 2 * np.abs(spectrum) / np.sum(window)

    magnitude[0] /= 2

    if len(envelope) % 2 == 0:
        magnitude[-1] /= 2

    return frequencies, magnitude


fig, axes = plt.subplots(
    3, 1,
    figsize=(13, 10)
)

colors = ["red", "orange", "blue"]

for ax, (file_id, condition), color in zip(
        axes, recordings.items(), colors):

    signal = load_signal(file_id)

    frequencies, magnitude = envelope_analysis(signal)

    valid = (frequencies >= 5) & (frequencies <= 500)

    f = frequencies[valid]
    m = magnitude[valid]

    ax.plot(f, m, color=color, linewidth=1)

    ax.set_title(condition + " - Envelope Spectrum")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.set_xlim(0, 500)
    ax.grid(True, alpha=0.3)

    peaks, _ = find_peaks(m)

    strongest = peaks[
        np.argsort(m[peaks])[-5:]
    ][::-1]

    print("\n" + "=" * 50)
    print("Condition:", condition)
    print("File:", file_id)
    print("Top envelope frequency peaks:")

    for index in strongest:

        print(
            f"{f[index]:.2f} Hz"
            f" | Magnitude: {m[index]:.6f}"
        )


plt.tight_layout()

plt.savefig("envelope_comparison.png", dpi=200)

plt.show()
