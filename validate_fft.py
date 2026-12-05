
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

N = 4096
FS = 12000
BINS = N // 2 + 1

# Original vibration windows
x = np.fromfile(
    "data/processed/vibration_windows.bin",
    dtype="<f4"
).reshape(-1, N).astype(np.float64)

# GPU-generated amplitude spectra
gpu = np.fromfile(
    "gpu_fft_amplitudes.bin",
    dtype="<f4"
).reshape(-1, BINS)

assert gpu.shape == (len(x), BINS)

# NumPy reference preprocessing
x = x - x.mean(axis=1, keepdims=True)

hann = np.hanning(N)

windowed = x * hann

# Reference FFT
reference = np.abs(
    np.fft.rfft(windowed, axis=1)
) / hann.sum()

# One-sided amplitude scaling
reference[:, 1:-1] *= 2

# Compare all frequency bins
error = np.abs(reference - gpu)

rmse = np.sqrt(np.mean(error**2))

passed = (
    np.isfinite(gpu).all()
    and np.allclose(
        gpu,
        reference,
        atol=2e-6,
        rtol=1e-4
    )
)

print("=" * 65)
print("NUMPY VS CUFFT NUMERICAL VALIDATION")
print("=" * 65)

print("Windows:", len(x))
print("Frequency bins per window:", BINS)
print("Validated coefficients:", gpu.size)
print("Maximum absolute error:", error.max())
print("RMSE:", rmse)
print("Validation:", "PASS" if passed else "FAIL")

# Frequency axis
frequency = np.fft.rfftfreq(N, d=1 / FS)

metadata = pd.read_csv(
    "data/processed/metadata.csv"
)

assert len(metadata) == len(x)

assert np.array_equal(
    metadata["window_id"],
    np.arange(len(x))
)

# Select one example window per fault class
fig, axes = plt.subplots(
    4, 1, figsize=(14, 12)
)

for ax, label in zip(axes, range(4)):

    index = metadata.index[
        metadata["label"] == label
    ][0]

    condition = metadata.loc[
        index, "condition"
    ]

    ax.plot(
        frequency,
        reference[index],
        label="NumPy FFT",
        linewidth=1.2
    )

    ax.plot(
        frequency,
        gpu[index],
        "--",
        label="CUDA cuFFT",
        linewidth=0.8
    )

    ax.set_title(
        f"{condition} — Window {index}"
    )

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0, FS / 2)
    ax.grid(alpha=0.25)
    ax.legend()

plt.tight_layout()

plt.savefig(
    "gpu_fft_validation.png",
    dpi=160
)

plt.close()

print("Saved gpu_fft_validation.png")

raise SystemExit(0 if passed else 1)
