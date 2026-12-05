
import time
import argparse

import numpy as np
import pandas as pd

from cuda_backend import CUDAClassifier

from cuda_feature_backend import (
    CUDAFeatureExtractor
)

from gpu_feature_pipeline import (
    extract_features
)

N = 4096

CLASS_NAMES = {
    0: "Healthy",
    1: "Inner Race Fault",
    2: "Ball Fault",
    3: "Outer Race Fault"
}


class GPUDiagnosticSystem:

    def __init__(self, batch_size=1):

        self.batch_size = batch_size
        self.closed = True

        self.feature_backend = (
            CUDAFeatureExtractor(batch_size)
        )

        try:
            self.classifier = CUDAClassifier(
                max_windows=batch_size
            )
        except Exception:
            self.feature_backend.close()
            raise

        self.closed = False


    def diagnose(self, signals, rpm):

        if self.closed:
            raise RuntimeError("System is closed")

        start = time.perf_counter()

        signals = np.asarray(
            signals, dtype=np.float64
        )

        rpm = np.asarray(
            rpm, dtype=np.float64
        )

        if signals.shape != (
            self.batch_size, N
        ):
            raise ValueError(
                "Invalid signal dimensions"
            )

        if rpm.shape != (self.batch_size,):
            raise ValueError("Invalid RPM dimensions")

        if not np.isfinite(signals).all():
            raise ValueError("Invalid signal values")

        if not np.isfinite(rpm).all() or (rpm <= 0).any():
            raise ValueError("Invalid RPM")

        # Retain original vibration intensity.
        raw_rms = np.sqrt(
            np.mean(signals ** 2, axis=1)
        )

        raw_peak = np.max(
            np.abs(signals), axis=1
        )

        if (raw_rms <= 1e-12).any():
            raise ValueError("Signal too weak")

        # GPU statistical and FFT processing
        features = extract_features(
            signals,
            rpm,
            normalize=True,
            backend=self.feature_backend
        )

        feature_done = time.perf_counter()

        # Persistent CUDA classification
        predictions, probabilities = (
            self.classifier.predict(features)
        )

        inference_done = time.perf_counter()

        output = pd.DataFrame({
            "window_id":
                np.arange(len(signals)),

            "rpm":
                rpm,

            "raw_rms":
                raw_rms,

            "raw_peak":
                raw_peak,

            "predicted_label":
                predictions,

            "predicted_condition": [
                CLASS_NAMES[int(p)]
                for p in predictions
            ],

            "model_probability":
                probabilities.max(axis=1),

            "p_healthy":
                probabilities[:, 0],

            "p_inner":
                probabilities[:, 1],

            "p_ball":
                probabilities[:, 2],

            "p_outer":
                probabilities[:, 3]
        })

        timings = {
            "feature_extraction_ms":
                (feature_done - start) * 1000,

            "inference_ms":
                (inference_done - feature_done) * 1000,

            "total_ms":
                (time.perf_counter() - start) * 1000
        }

        return output, features, timings


    def close(self):

        if not self.closed:

            try:
                self.classifier.close()
            finally:
                self.feature_backend.close()
                self.closed = True


    def __enter__(self):
        return self


    def __exit__(self, exc_type, exc, tb):
        self.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=450
    )

    parser.add_argument(
        "--output",
        default="gpu_diagnostic_results.csv"
    )

    args = parser.parse_args()

    signals = np.fromfile(
        "data/processed/vibration_windows.bin",
        dtype="<f4"
    ).reshape(-1, N)

    metadata = pd.read_csv(
        "data/processed/metadata.csv"
    )

    assert len(signals) == len(metadata)

    if not 0 < args.limit <= len(signals):
        raise ValueError("Invalid limit")

    signals = signals[:args.limit]

    metadata = metadata.iloc[:args.limit]

    rpm = metadata["rpm"].to_numpy()

    with GPUDiagnosticSystem(
        batch_size=len(signals)
    ) as system:

        output, features, timings = (
            system.diagnose(signals, rpm)
        )

    output["actual_label"] = metadata[
        "label"
    ].to_numpy()

    output["recording_id"] = metadata[
        "recording_id"
    ].to_numpy()

    output["motor_load_hp"] = metadata[
        "motor_load_hp"
    ].to_numpy()

    output.to_csv(
        args.output,
        index=False
    )

    print("=" * 65)
    print("GPU-ACCELERATED DIAGNOSTIC SYSTEM")
    print("=" * 65)

    print("Windows:", len(signals))
    print("Features:", features.shape[1])

    print("\nTIMING RESULTS")

    for name, value in timings.items():
        print(f"{name:25s}: {value:.6f}")

    print("\nPREDICTED CONDITIONS")

    print(
        output["predicted_condition"]
        .value_counts()
    )

    print("\nFIRST FIVE PREDICTIONS")

    print(
        output[
            [
                "window_id",
                "predicted_condition",
                "model_probability",
                "raw_rms"
            ]
        ].head().to_string(index=False)
    )

    print("\nSaved:", args.output)
    print("GPU DIAGNOSTIC PROCESSING COMPLETE")


if __name__ == "__main__":
    main()
