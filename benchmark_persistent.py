
import time

import numpy as np
import pandas as pd
import joblib

from cuda_backend import CUDAClassifier

from feature_pipeline import extract_features

N = 4096
WARMUP = 10
RUNS = 100

features = np.fromfile(
    "models/test_features.bin",
    dtype="<f4"
).reshape(-1, 33)

expected = np.fromfile(
    "models/expected_predictions.bin",
    dtype="<i4"
)

expected_prob = np.fromfile(
    "models/expected_probabilities.bin",
    dtype="<f4"
).reshape(-1, 4)

signals = np.fromfile(
    "data/processed/vibration_windows.bin",
    dtype="<f4"
).reshape(-1, N)

metadata = pd.read_csv(
    "data/processed/metadata.csv"
)

rpm = metadata["rpm"].to_numpy()

assert len(signals) == len(features)
assert len(features) == len(expected)
assert len(features) == len(expected_prob)

reference_model = joblib.load(
    "models/logistic_regression.joblib"
)

print("=" * 65)
print("PERSISTENT CUDA INFERENCE BENCHMARK")
print("=" * 65)

start = time.perf_counter()

backend = CUDAClassifier(
    max_windows=len(features)
)

initialization_ms = (
    time.perf_counter() - start
) * 1000

print(
    "One-time initialization:",
    f"{initialization_ms:.6f} ms"
)

rows = []
all_passed = True

with backend:

    # Select evenly spaced windows so that
    # larger batches represent multiple classes.
    for batch_size in [1, 8, 32, 128, 450]:

        indices = np.linspace(
            0,
            len(features) - 1,
            batch_size,
            dtype=int
        )

        x = features[indices]

        batch_signals = signals[indices]
        batch_rpm = rpm[indices]

        # ================================
        # Validate direct CUDA predictions
        # ================================

        pred, prob = backend.predict(x)

        prediction_pass = np.array_equal(
            pred,
            expected[indices]
        )

        probability_error = np.max(
            np.abs(
                prob - expected_prob[indices]
            )
        )

        # ================================
        # Benchmark persistent inference
        # ================================

        inference_times = []

        for i in range(WARMUP + RUNS):

            start = time.perf_counter()

            pred, prob = backend.predict(x)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            if i >= WARMUP:
                inference_times.append(elapsed)

        # ================================
        # Complete hybrid pipeline
        # ================================

        pipeline_times = []

        for i in range(3 + 10):

            start = time.perf_counter()

            extracted = extract_features(
                batch_signals,
                batch_rpm,
                normalize=True
            )

            pipeline_pred, pipeline_prob = (
                backend.predict(extracted)
            )

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            if i >= 3:
                pipeline_times.append(elapsed)

        # Validate raw-signal pipeline
        python_pred = reference_model.predict(
            extracted
        )

        python_prob = reference_model.predict_proba(
            extracted
        )

        pipeline_agreement = np.array_equal(
            pipeline_pred,
            python_pred
        )

        pipeline_error = np.max(
            np.abs(pipeline_prob - python_prob)
        )

        passed = (
            prediction_pass
            and probability_error <= 1e-4
            and pipeline_agreement
            and pipeline_error <= 1e-4
        )

        all_passed &= passed

        inference_ms = np.median(
            inference_times
        )

        pipeline_ms = np.median(
            pipeline_times
        )

        rows.append({
            "batch_size": batch_size,
            "initialization_ms": initialization_ms,
            "inference_median_ms": inference_ms,
            "pipeline_median_ms": pipeline_ms,
            "max_probability_error": probability_error,
            "pipeline_probability_error": pipeline_error,
            "validation": "PASS" if passed else "FAIL"
        })

        print("\nBatch size:", batch_size)

        print(
            "Persistent inference median:",
            f"{inference_ms:.6f} ms"
        )

        print(
            "Full hybrid pipeline median:",
            f"{pipeline_ms:.6f} ms"
        )

        print(
            "Maximum probability error:",
            f"{probability_error:.6e}"
        )

        print(
            "Validation:",
            "PASS" if passed else "FAIL"
        )

summary = pd.DataFrame(rows)

summary.to_csv(
    "persistent_benchmark_results.csv",
    index=False
)

print("\n" + "=" * 65)
print("FINAL BENCHMARK SUMMARY")
print("=" * 65)

print(summary.to_string(index=False))

print(
    "\nOverall validation:",
    "PASS" if all_passed else "FAIL"
)

print("Saved persistent_benchmark_results.csv")

raise SystemExit(0 if all_passed else 1)
