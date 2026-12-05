
import numpy as np
import pandas as pd

cpu = pd.read_csv("cpu_features.csv")
gpu = pd.read_csv("gpu_optimized_features.csv")

features = [
    "mean",
    "rms",
    "stddev",
    "peak",
    "crest_factor",
    "kurtosis",
    "energy"
]

assert len(cpu) == len(gpu) == 450

assert np.array_equal(
    cpu["window_id"],
    gpu["window_id"]
)

passed = True

print("=" * 70)
print("CPU VS FINAL OPTIMIZED CUDA ENGINE")
print("=" * 70)

for feature in features:

    a = cpu[feature].to_numpy()
    b = gpu[feature].to_numpy()

    error = np.abs(a - b)

    relative = error / np.maximum(
        np.abs(a), 1e-12
    )

    result = (
        np.isfinite(a).all()
        and np.isfinite(b).all()
        and np.allclose(
            b, a,
            rtol=1e-5,
            atol=1e-7
        )
    )

    passed = passed and result

    print(
        f"{feature:15s} | "
        f"Max abs: {error.max():.3e} | "
        f"Max rel: {relative.max():.3e} | "
        f"{'PASS' if result else 'FAIL'}"
    )

print("=" * 70)
print("Validated windows:", len(cpu))
print("Validated features:", len(cpu) * 7)

print(
    "FINAL RESULT:",
    "PASS" if passed else "FAIL"
)

raise SystemExit(0 if passed else 1)
