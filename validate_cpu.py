
import numpy as np
import pandas as pd

WINDOW_SIZE = 4096

BINARY_FILE = "data/processed/vibration_windows.bin"
CPU_FEATURE_FILE = "cpu_features.csv"

# Load original binary vibration data
X = np.fromfile(
    BINARY_FILE,
    dtype="<f4"
).reshape(-1, WINDOW_SIZE)

# Use float64 for reference calculations
X = X.astype(np.float64)

# Load C++ results
cpu = pd.read_csv(CPU_FEATURE_FILE)

assert len(cpu) == len(X)

assert np.array_equal(
    cpu["window_id"].to_numpy(),
    np.arange(len(X))
)

# Python reference calculations
mean = np.mean(X, axis=1)

rms = np.sqrt(
    np.mean(X ** 2, axis=1)
)

stddev = np.std(X, axis=1)

peak = np.max(
    np.abs(X), axis=1
)

energy = np.sum(X ** 2, axis=1)

crest_factor = np.divide(
    peak,
    rms,
    out=np.zeros_like(rms),
    where=rms > 0
)

centered = X - mean[:, None]

variance = np.mean(
    centered ** 2, axis=1
)

fourth_moment = np.mean(
    centered ** 4, axis=1
)

kurtosis = np.divide(
    fourth_moment,
    variance ** 2,
    out=np.zeros_like(variance),
    where=variance > 0
)

reference = {
    "mean": mean,
    "rms": rms,
    "stddev": stddev,
    "peak": peak,
    "crest_factor": crest_factor,
    "kurtosis": kurtosis,
    "energy": energy
}

print("=" * 65)
print("PYTHON VS C++ NUMERICAL VALIDATION")
print("=" * 65)

all_passed = True

for name, expected in reference.items():

    actual = cpu[name].to_numpy()

    error = np.abs(actual - expected)

    passed = np.allclose(
        actual,
        expected,
        rtol=1e-8,
        atol=1e-10
    )

    all_passed &= passed

    status = "PASS" if passed else "FAIL"

    print(
        f"{name:15s} | "
        f"Max error: {error.max():.3e} | "
        f"{status}"
    )

print("=" * 65)
print("Validated windows:", len(X))
print("Validated features:", len(X) * len(reference))

if all_passed:
    print("FINAL RESULT: ALL FEATURES PASSED")
else:
    print("FINAL RESULT: VALIDATION FAILED")
    raise SystemExit(1)
