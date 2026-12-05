
import time

import numpy as np
import pandas as pd

from feature_pipeline import (
    extract_features,
    normalize_signals
)

from cuda_feature_backend import CUDAFeatureExtractor

N = 4096

signals = np.fromfile(
    "data/processed/vibration_windows.bin",
    dtype="<f4"
).reshape(-1, N).astype(np.float64)

metadata = pd.read_csv(
    "data/processed/metadata.csv"
)

rpm = metadata["rpm"].to_numpy()

assert len(signals) == len(metadata)

assert np.array_equal(
    metadata["window_id"],
    np.arange(len(signals))
)

normalized = normalize_signals(signals)

reference = extract_features(
    signals,
    rpm,
    normalize=True
)

# NumPy FFT reference
centered = normalized - normalized.mean(
    axis=1,
    keepdims=True
)

hann = np.hanning(N)

expected_fft = np.abs(
    np.fft.rfft(
        centered * hann,
        axis=1
    )
) / hann.sum()

expected_fft[:, 1:-1] *= 2

names = [
    "mean",
    "rms",
    "stddev",
    "peak",
    "crest_factor",
    "kurtosis",
    "energy"
]

print("=" * 65)
print("PERSISTENT CUDA FEATURE VALIDATION")
print("=" * 65)

rows = []

all_passed = True

for batch in [1, 8, 32, 128, 450]:

    indices = np.linspace(
        0,
        len(signals) - 1,
        batch,
        dtype=int
    )

    x = normalized[indices]

    start = time.perf_counter()

    with CUDAFeatureExtractor(batch) as backend:

        initialization = (
            time.perf_counter() - start
        ) * 1000

        times = []

        for i in range(110):

            start = time.perf_counter()

            stats, amplitudes = backend.extract(x)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            if i >= 10:
                times.append(elapsed)

        stats_reference = reference[
            indices, :7
        ]

        fft_reference = expected_fft[
            indices
        ]

        stats_pass = np.allclose(
            stats,
            stats_reference,
            rtol=1e-5,
            atol=1e-7
        )

        fft_pass = np.allclose(
            amplitudes,
            fft_reference,
            rtol=1e-4,
            atol=2e-6
        )

        stats_error = np.max(
            np.abs(stats - stats_reference)
        )

        fft_error = np.max(
            np.abs(amplitudes - fft_reference)
        )

        passed = stats_pass and fft_pass

        all_passed &= passed

        latency = np.median(times)

        print("\nBatch size:", batch)

        print(
            "Initialization:",
            f"{initialization:.6f} ms"
        )

        print(
            "GPU statistics + FFT:",
            f"{latency:.6f} ms"
        )

        print(
            "Statistics max error:",
            f"{stats_error:.6e}"
        )

        print(
            "FFT max error:",
            f"{fft_error:.6e}"
        )

        print(
            "Statistics:",
            "PASS" if stats_pass else "FAIL"
        )

        print(
            "FFT:",
            "PASS" if fft_pass else "FAIL"
        )

        if batch == 450:

            print("\nPer-feature validation:")

            for j, name in enumerate(names):

                error = np.max(
                    np.abs(
                        stats[:, j]
                        - stats_reference[:, j]
                    )
                )

                print(
                    f"{name:20s}: {error:.6e}"
                )

        rows.append({
            "batch_size": batch,
            "initialization_ms": initialization,
            "gpu_features_median_ms": latency,
            "statistics_max_error": stats_error,
            "fft_max_error": fft_error,
            "validation": "PASS" if passed else "FAIL"
        })

pd.DataFrame(rows).to_csv(
    "cuda_feature_benchmark.csv",
    index=False
)

print("\nOverall validation:",
      "PASS" if all_passed else "FAIL")

print("Saved cuda_feature_benchmark.csv")

raise SystemExit(0 if all_passed else 1)
