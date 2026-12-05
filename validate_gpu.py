
import numpy as np
import pandas as pd

print("=" * 75)
print("CPU VS CUDA GPU NUMERICAL VALIDATION")
print("=" * 75)

cpu = pd.read_csv("cpu_features.csv")
gpu = pd.read_csv("gpu_features.csv")

features = [
    "mean",
    "rms",
    "stddev",
    "peak",
    "crest_factor",
    "kurtosis",
    "energy"
]

# Validate dataset dimensions
assert len(cpu) == len(gpu), "Window count mismatch"

assert np.array_equal(
    cpu["window_id"].to_numpy(),
    gpu["window_id"].to_numpy()
), "Window ID mismatch"

all_passed = True

for feature in features:

    cpu_values = cpu[feature].to_numpy()
    gpu_values = gpu[feature].to_numpy()

    absolute_error = np.abs(
        cpu_values - gpu_values
    )

    relative_error = absolute_error / np.maximum(
        np.abs(cpu_values), 1e-12
    )

    passed = np.allclose(
        cpu_values,
        gpu_values,
        rtol=1e-8,
        atol=1e-10
    )

    all_passed = all_passed and passed

    status = "PASS" if passed else "FAIL"

    print(
        f"{feature:15s} | "
        f"Max abs: {absolute_error.max():.3e} | "
        f"Max rel: {relative_error.max():.3e} | "
        f"{status}"
    )

print("=" * 75)

print("Validated windows:", len(cpu))

print(
    "Validated features:",
    len(cpu) * len(features)
)

if all_passed:
    print("FINAL RESULT: ALL GPU FEATURES PASSED")
else:
    print("FINAL RESULT: GPU VALIDATION FAILED")
    raise SystemExit(1)
