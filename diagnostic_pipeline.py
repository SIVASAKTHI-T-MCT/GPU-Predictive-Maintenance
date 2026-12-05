
import argparse
import json
import subprocess
import tempfile
import time

from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from feature_pipeline import extract_features

ROOT = Path(__file__).resolve().parent

N = 4096

CLASS_NAMES = {
    0: "Healthy",
    1: "Inner Race Fault",
    2: "Ball Fault",
    3: "Outer Race Fault"
}


# =========================================
# REUSABLE DIAGNOSTIC FUNCTION
# =========================================

def diagnose(signals, rpm):

    start = time.perf_counter()

    signals = np.asarray(
        signals, dtype=np.float64
    )

    rpm = np.asarray(
        rpm, dtype=np.float64
    )

    if signals.ndim != 2 or signals.shape[1] != N:
        raise ValueError("Invalid signal dimensions")

    if len(signals) != len(rpm):
        raise ValueError("RPM count mismatch")

    if not np.isfinite(signals).all():
        raise ValueError("Non-finite vibration data")

    if not np.isfinite(rpm).all() or (rpm <= 0).any():
        raise ValueError("Invalid shaft RPM")

    # Preserve original vibration intensity
    raw_rms = np.sqrt(
        np.mean(signals ** 2, axis=1)
    )

    raw_peak = np.max(
        np.abs(signals), axis=1
    )

    if (raw_rms <= 1e-12).any():
        raise ValueError(
            "Zero or near-zero signal detected"
        )

    # Extract normalized diagnostic features
    features = extract_features(
        signals,
        rpm,
        normalize=True
    )

    feature_done = time.perf_counter()

    # Run CUDA inference using temporary files
    with tempfile.TemporaryDirectory() as tmp:

        folder = Path(tmp)

        input_file = folder / "features.bin"

        prediction_file = folder / "predictions.bin"

        probability_file = folder / "probabilities.bin"

        features.astype("<f4").tofile(
            input_file
        )

        result = subprocess.run(
            [
                str(ROOT / "predict_cuda"),
                str(input_file),
                str(prediction_file),
                str(probability_file)
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True
        )

        predictions = np.fromfile(
            prediction_file,
            dtype="<i4"
        )

        probabilities = np.fromfile(
            probability_file,
            dtype="<f4"
        ).reshape(-1, 4)

    inference_done = time.perf_counter()

    assert len(predictions) == len(signals)
    assert probabilities.shape == (len(signals), 4)

    assert np.isfinite(probabilities).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6
    )

    classes = np.fromfile(
        ROOT / "models/lr_classes.bin",
        dtype="<i4"
    )

    predicted_classes = classes[
        probabilities.argmax(axis=1)
    ]

    assert np.array_equal(
        predicted_classes,
        predictions
    )

    probability_map = {
        int(c): probabilities[:, i]
        for i, c in enumerate(classes)
    }

    output = pd.DataFrame({
        "window_id": np.arange(len(signals)),
        "rpm": rpm,
        "raw_rms": raw_rms,
        "raw_peak": raw_peak,
        "predicted_label": predictions,

        "predicted_condition": [
            CLASS_NAMES[int(p)]
            for p in predictions
        ],

        "model_probability":
            probabilities.max(axis=1),

        "p_healthy": probability_map[0],
        "p_inner": probability_map[1],
        "p_ball": probability_map[2],
        "p_outer": probability_map[3]
    })

    timings = {
        "feature_extraction_ms":
            (feature_done - start) * 1000,

        "inference_process_ms":
            (inference_done - feature_done) * 1000,

        "total_diagnostic_ms":
            (time.perf_counter() - start) * 1000
    }

    return output, features, timings, result.stdout


# =========================================
# MAIN APPLICATION
# =========================================

def main():

    parser = argparse.ArgumentParser(
        description="CUDA bearing diagnostic pipeline"
    )

    parser.add_argument(
        "--input",
        default=str(
            ROOT / "data/processed/vibration_windows.bin"
        )
    )

    parser.add_argument(
        "--metadata",
        default=str(
            ROOT / "data/processed/metadata.csv"
        )
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--output",
        default="diagnostic_results.csv"
    )

    args = parser.parse_args()

    signals = np.fromfile(
        args.input,
        dtype="<f4"
    ).reshape(-1, N)

    metadata = pd.read_csv(args.metadata)

    assert len(signals) == len(metadata)

    assert np.array_equal(
        metadata["window_id"].to_numpy(),
        np.arange(len(signals))
    )

    if args.limit is not None:

        if args.limit <= 0:
            raise ValueError("Limit must be positive")

        signals = signals[:args.limit]

        metadata = metadata.iloc[
            :args.limit
        ].reset_index(drop=True)

    rpm = metadata["rpm"].to_numpy()

    output, features, timings, cuda_log = diagnose(
        signals,
        rpm
    )

    # Independent implementation comparison
    # Only load models created by this project.
    lr = joblib.load(
        ROOT / "models/logistic_regression.joblib"
    )

    rf = joblib.load(
        ROOT / "models/random_forest.joblib"
    )

    lr_predictions = lr.predict(features)

    rf_predictions = rf.predict(features)

    python_probabilities = lr.predict_proba(
        features
    )

    gpu_probabilities = output[
        ["p_healthy", "p_inner", "p_ball", "p_outer"]
    ].to_numpy()

    assert np.array_equal(
        lr.classes_,
        np.array([0, 1, 2, 3])
    )

    agreement = np.mean(
        lr_predictions
        == output["predicted_label"]
    )

    probability_error = np.max(
        np.abs(
            gpu_probabilities
            - python_probabilities
        )
    )

    output["python_lr_prediction"] = lr_predictions

    output["random_forest_prediction"] = rf_predictions

    output["model_agreement"] = (
        rf_predictions
        == output["predicted_label"]
    )

    if "label" in metadata.columns:

        output["actual_label"] = metadata[
            "label"
        ].to_numpy()

    if "recording_id" in metadata.columns:

        output["recording_id"] = metadata[
            "recording_id"
        ].to_numpy()

    if "motor_load_hp" in metadata.columns:

        output["motor_load_hp"] = metadata[
            "motor_load_hp"
        ].to_numpy()

    output.to_csv(
        args.output,
        index=False
    )

    report = {
        "windows": len(signals),

        "feature_count": features.shape[1],

        "cuda_python_agreement":
            float(agreement),

        "maximum_probability_error":
            float(probability_error),

        "random_forest_cuda_agreement":
            float(output["model_agreement"].mean()),

        "timings": timings
    }

    with open(
        "diagnostic_pipeline_report.json", "w"
    ) as file:

        json.dump(report, file, indent=4)

    print("=" * 65)
    print("INTEGRATED BEARING DIAGNOSTIC PIPELINE")
    print("=" * 65)

    print("Processed windows:", len(signals))

    print("Features per window:", features.shape[1])

    print("\nCUDA EXECUTION")
    print(cuda_log)

    print("IMPLEMENTATION VALIDATION")

    print(
        "CUDA vs Python agreement:",
        f"{agreement * 100:.4f}%"
    )

    print(
        "Maximum probability error:",
        f"{probability_error:.6e}"
    )

    print(
        "Random Forest vs CUDA agreement:",
        f"{output['model_agreement'].mean() * 100:.4f}%"
    )

    print("\nTIMING RESULTS")

    for name, value in timings.items():

        print(f"{name:30s}: {value:.6f}")

    print("\nPREDICTED CONDITIONS")

    print(
        output["predicted_condition"].value_counts()
    )

    print("\nFIRST FIVE DIAGNOSTIC RESULTS")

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

    passed = (
        agreement == 1.0
        and probability_error <= 1e-4
    )

    print(
        "\nPIPELINE VALIDATION:",
        "PASS" if passed else "FAIL"
    )

    print("Saved:", args.output)

    print(
        "Saved diagnostic_pipeline_report.json"
    )

    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
