
import time
import joblib

import numpy as np
import pandas as pd

from feature_pipeline import (
    extract_features as cpu_extract
)

from gpu_feature_pipeline import (
    extract_features as gpu_extract
)

from cuda_backend import CUDAClassifier

from cuda_feature_backend import (
    CUDAFeatureExtractor
)

N = 4096
WARMUP = 3
RUNS = 20

signals = np.fromfile(
    "data/processed/vibration_windows.bin",
    dtype="<f4"
).reshape(-1, N).astype(np.float64)

metadata = pd.read_csv(
    "data/processed/metadata.csv"
)

assert len(signals) == len(metadata)

assert np.array_equal(
    metadata["window_id"],
    np.arange(len(signals))
)

rpm = metadata["rpm"].to_numpy()

model = joblib.load(
    "models/logistic_regression.joblib"
)

reference_table = pd.read_csv(
    "final_features.csv"
)

excluded = [
    "window_id",
    "recording_id",
    "label",
    "condition",
    "motor_load_hp",
    "rpm"
]

names = [
    c for c in reference_table.columns
    if c not in excluded
]

assert len(names) == 33

rows = []
all_passed = True

print("=" * 70)
print("FINAL CPU VS GPU DIAGNOSTIC BENCHMARK")
print("=" * 70)


with CUDAClassifier(
    max_windows=len(signals)
) as classifier:

    for batch in [1, 8, 32, 128, 450]:

        indices = np.linspace(
            0,
            len(signals) - 1,
            batch,
            dtype=int
        )

        x = signals[indices]
        speed = rpm[indices]

        cpu_times = []
        hybrid_times = []
        gpu_times = []

        with CUDAFeatureExtractor(batch) as backend:

            def run_cpu():

                start = time.perf_counter()

                features = cpu_extract(
                    x,
                    speed,
                    normalize=True
                )

                probabilities = model.predict_proba(
                    features
                )

                predictions = model.classes_[
                    probabilities.argmax(axis=1)
                ]

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

                return (
                    elapsed,
                    features,
                    predictions,
                    probabilities
                )


            def run_hybrid():

                start = time.perf_counter()

                features = cpu_extract(
                    x,
                    speed,
                    normalize=True
                )

                predictions, probabilities = (
                    classifier.predict(features)
                )

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

                return (
                    elapsed,
                    predictions,
                    probabilities
                )


            def run_gpu():

                start = time.perf_counter()

                features = gpu_extract(
                    x,
                    speed,
                    normalize=True,
                    backend=backend
                )

                predictions, probabilities = (
                    classifier.predict(features)
                )

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

                return (
                    elapsed,
                    features,
                    predictions,
                    probabilities
                )


            # Rotate benchmark order.
            runners = [
                run_cpu,
                run_hybrid,
                run_gpu
            ]

            for i in range(WARMUP + RUNS):

                results = {}

                for j in range(3):

                    index = (i + j) % 3

                    results[index] = runners[index]()

                cpu_result = results[0]
                hybrid_result = results[1]
                gpu_result = results[2]

                if i >= WARMUP:

                    cpu_times.append(cpu_result[0])

                    hybrid_times.append(
                        hybrid_result[0]
                    )

                    gpu_times.append(gpu_result[0])

            _, cpu_f, cpu_pred, cpu_prob = cpu_result

            _, hybrid_pred, hybrid_prob = hybrid_result

            _, gpu_f, gpu_pred, gpu_prob = gpu_result

            feature_error = np.abs(cpu_f - gpu_f)

            probability_error = np.max(
                np.abs(cpu_prob - gpu_prob)
            )

            agreement = np.mean(
                cpu_pred == gpu_pred
            )

            hybrid_agreement = np.array_equal(
                cpu_pred,
                hybrid_pred
            )

            hybrid_error = np.max(
                np.abs(cpu_prob - hybrid_prob)
            )

            passed = (
                np.isfinite(gpu_f).all()
                and np.isfinite(gpu_prob).all()
                and agreement == 1.0
                and hybrid_agreement
                and probability_error <= 1e-4
                and hybrid_error <= 1e-4
            )

            all_passed &= passed

            cpu_ms = np.median(cpu_times)

            hybrid_ms = np.median(hybrid_times)

            gpu_ms = np.median(gpu_times)

            print("\n" + "=" * 65)

            print("Batch size:", batch)

            print(
                "CPU-only pipeline:",
                f"{cpu_ms:.6f} ms"
            )

            print(
                "CPU features + CUDA inference:",
                f"{hybrid_ms:.6f} ms"
            )

            print(
                "GPU-assisted feature pipeline:",
                f"{gpu_ms:.6f} ms"
            )

            print(
                "Speedup vs CPU:",
                f"{cpu_ms / gpu_ms:.4f}x"
            )

            print(
                "Prediction agreement:",
                f"{agreement * 100:.2f}%"
            )

            print(
                "Maximum probability error:",
                f"{probability_error:.6e}"
            )

            print(
                "Validation:",
                "PASS" if passed else "FAIL"
            )

            if batch == 450:

                print("\nPER-FEATURE MAXIMUM ERRORS")

                for j, name in enumerate(names):

                    print(
                        f"{name:35s}: "
                        f"{feature_error[:, j].max():.6e}"
                    )

                pd.DataFrame({
                    "feature": names,
                    "maximum_absolute_error":
                        feature_error.max(axis=0)
                }).to_csv(
                    "final_feature_errors.csv",
                    index=False
                )

            rows.append({
                "batch_size": batch,

                "cpu_pipeline_ms":
                    cpu_ms,

                "hybrid_pipeline_ms":
                    hybrid_ms,

                "gpu_pipeline_ms":
                    gpu_ms,

                "speedup_vs_cpu":
                    cpu_ms / gpu_ms,

                "speedup_vs_hybrid":
                    hybrid_ms / gpu_ms,

                "prediction_agreement":
                    agreement,

                "maximum_probability_error":
                    probability_error,

                "validation":
                    "PASS" if passed else "FAIL"
            })

summary = pd.DataFrame(rows)

summary.to_csv(
    "final_pipeline_benchmark.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL BENCHMARK SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))

print(
    "\nOverall validation:",
    "PASS" if all_passed else "FAIL"
)

print("Saved final_pipeline_benchmark.csv")
print("Saved final_feature_errors.csv")

raise SystemExit(0 if all_passed else 1)
