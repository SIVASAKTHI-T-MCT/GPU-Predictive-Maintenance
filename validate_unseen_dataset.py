
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from scipy.io import loadmat

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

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
FS = 12000

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data/unseen_test"
MODEL_DIR = ROOT / "models"

CLASS_NAMES = [
    "Healthy",
    "Inner Race Fault",
    "Ball Fault",
    "Outer Race Fault"
]

# =========================================
# 1. DEFINE UNSEEN RECORDINGS
# =========================================

recording_groups = [
    (0.014, 1, [169, 170, 171, 172]),
    (0.014, 2, [185, 186, 187, 188]),
    (0.014, 3, [197, 198, 199, 200]),

    (0.021, 1, [209, 210, 211, 212]),
    (0.021, 2, [222, 223, 224, 225]),
    (0.021, 3, [234, 235, 236, 237])
]

signal_batches = []
metadata_rows = []

window_id = 0

print("=" * 70)
print("UNSEEN BEARING DEFECT SIZE VALIDATION")
print("=" * 70)

# =========================================
# 2. LOAD AND WINDOW TEST SIGNALS
# =========================================

for defect_size, label, file_ids in recording_groups:

    for load, file_id in enumerate(file_ids):

        path = DATA_DIR / f"{file_id}.mat"

        data = loadmat(path)

        signal_key = f"X{file_id:03d}_DE_time"
        rpm_key = f"X{file_id:03d}RPM"

        signal = data[signal_key].ravel()
        rpm = float(data[rpm_key].ravel()[0])

        assert np.isfinite(signal).all()
        assert np.isfinite(rpm) and rpm > 0

        count = len(signal) // N

        windows = signal[
            :count * N
        ].reshape(count, N).astype(np.float32)

        signal_batches.append(windows)

        for index in range(count):

            metadata_rows.append({
                "window_id": window_id,
                "recording_id": file_id,
                "defect_size_inch": defect_size,
                "motor_load_hp": load,
                "rpm": rpm,
                "actual_label": label,
                "actual_condition": CLASS_NAMES[label],
                "start_sample": index * N
            })

            window_id += 1

        print(
            f"Recording {file_id} | "
            f"Defect {defect_size:.3f} inch | "
            f"{CLASS_NAMES[label]} | "
            f"{count} windows"
        )

signals = np.vstack(signal_batches)

metadata = pd.DataFrame(metadata_rows)

rpm = metadata["rpm"].to_numpy()
y = metadata["actual_label"].to_numpy()

assert len(signals) == len(metadata)

assert metadata["recording_id"].nunique() == 24

assert signals.shape[1] == N

assert set(np.unique(y)) == {1, 2, 3}

# Verify no recording ID overlaps
# with the original training dataset.

training_metadata = pd.read_csv(
    ROOT / "data/processed/metadata.csv"
)

assert set(
    training_metadata["recording_id"]
).isdisjoint(
    set(metadata["recording_id"])
)

print("\nRecording separation: PASS")
print("Test recordings:", 24)
print("Test windows:", len(signals))
print("Total samples:", signals.size)

# =========================================
# 3. LOAD FROZEN MODELS
# =========================================

model_files = [
    "random_forest.joblib",
    "logistic_regression.joblib",
    "lr_weights.bin",
    "lr_bias.bin",
    "lr_classes.bin"
]


def model_hashes():

    return {
        name: hashlib.sha256(
            (MODEL_DIR / name).read_bytes()
        ).hexdigest()

        for name in model_files
    }


hashes_before = model_hashes()

rf = joblib.load(
    MODEL_DIR / "random_forest.joblib"
)

lr = joblib.load(
    MODEL_DIR / "logistic_regression.joblib"
)

print("\nFrozen models loaded.")
print("No training or fitting performed.")

# =========================================
# 4. CPU REFERENCE PIPELINE
# =========================================

start = time.perf_counter()

cpu_features = cpu_extract(
    signals,
    rpm,
    normalize=True
)

lr_probabilities = lr.predict_proba(
    cpu_features
)

lr_predictions = lr.predict(
    cpu_features
)

cpu_ms = (
    time.perf_counter() - start
) * 1000

# =========================================
# 5. RANDOM FOREST CLASSIFICATION
# =========================================

start = time.perf_counter()

rf_predictions = rf.predict(
    cpu_features
)

rf_probabilities = rf.predict_proba(
    cpu_features
)

rf_ms = (
    time.perf_counter() - start
) * 1000

# =========================================
# 6. GPU-ACCELERATED CLASSIFICATION
# =========================================

with CUDAFeatureExtractor(
    len(signals)
) as feature_backend:

    with CUDAClassifier(
        max_windows=len(signals)
    ) as classifier:

        # Warm up the GPU pipeline.
        warm_features = gpu_extract(
            signals,
            rpm,
            normalize=True,
            backend=feature_backend
        )

        classifier.predict(warm_features)

        start = time.perf_counter()

        gpu_features = gpu_extract(
            signals,
            rpm,
            normalize=True,
            backend=feature_backend
        )

        gpu_predictions, gpu_probabilities = (
            classifier.predict(gpu_features)
        )

        gpu_ms = (
            time.perf_counter() - start
        ) * 1000

assert np.isfinite(gpu_features).all()
assert np.isfinite(gpu_probabilities).all()

assert np.allclose(
    gpu_probabilities.sum(axis=1),
    1.0,
    atol=1e-6
)

# =========================================
# 7. IMPLEMENTATION AGREEMENT
# =========================================

agreement = np.mean(
    lr_predictions == gpu_predictions
)

max_probability_error = np.max(
    np.abs(
        lr_probabilities - gpu_probabilities
    )
)

print("\n" + "=" * 70)
print("CPU VS CUDA IMPLEMENTATION VALIDATION")
print("=" * 70)

print(
    "Prediction agreement:",
    f"{agreement * 100:.4f}%"
)

print(
    "Maximum probability error:",
    f"{max_probability_error:.6e}"
)

implementation_passed = (
    agreement == 1.0
    and max_probability_error <= 1e-4
)

print(
    "Implementation validation:",
    "PASS" if implementation_passed else "FAIL"
)

# =========================================
# 8. SAVE WINDOW-LEVEL PREDICTIONS
# =========================================

output = metadata.copy()

output["rf_prediction"] = rf_predictions

output["python_lr_prediction"] = lr_predictions

output["cuda_lr_prediction"] = gpu_predictions

output["rf_probability"] = (
    rf_probabilities.max(axis=1)
)

output["cuda_probability"] = (
    gpu_probabilities.max(axis=1)
)

output["rf_correct"] = (
    rf_predictions == y
)

output["cuda_correct"] = (
    gpu_predictions == y
)

for i, name in enumerate([
    "healthy", "inner", "ball", "outer"
]):

    output[f"cuda_p_{name}"] = (
        gpu_probabilities[:, i]
    )

output.to_csv(
    "unseen_predictions.csv",
    index=False
)

# =========================================
# 9. MODEL PERFORMANCE
# =========================================

models = {
    "Random Forest": rf_predictions,
    "Python Logistic Regression": lr_predictions,
    "CUDA Logistic Regression": gpu_predictions
}

summary_rows = []

for name, predictions in models.items():

    accuracy = accuracy_score(
        y, predictions
    )

    macro_f1 = f1_score(
        y,
        predictions,
        labels=[1, 2, 3],
        average="macro",
        zero_division=0
    )

    false_healthy = int(
        np.sum(predictions == 0)
    )

    summary_rows.append({
        "model": name,
        "test_windows": len(y),
        "correct_predictions": int(
            np.sum(predictions == y)
        ),
        "accuracy": accuracy,
        "macro_f1_fault_classes": macro_f1,
        "false_healthy_predictions": false_healthy,
        "false_healthy_rate": (
            false_healthy / len(y)
        )
    })

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    print(
        classification_report(
            y,
            predictions,
            labels=[0, 1, 2, 3],
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    "unseen_model_summary.csv",
    index=False
)

print("\nMODEL SUMMARY")

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# =========================================
# 10. DEFECT SIZE AND MOTOR LOAD ANALYSIS
# =========================================

group_rows = []

for name, predictions in models.items():

    for size in [0.014, 0.021]:

        size_mask = (
            metadata["defect_size_inch"]
            .to_numpy() == size
        )

        for load in [0, 1, 2, 3]:

            mask = size_mask & (
                metadata["motor_load_hp"]
                .to_numpy() == load
            )

            group_rows.append({
                "model": name,
                "defect_size_inch": size,
                "motor_load_hp": load,
                "windows": int(mask.sum()),
                "accuracy": accuracy_score(
                    y[mask],
                    predictions[mask]
                ),
                "macro_f1": f1_score(
                    y[mask],
                    predictions[mask],
                    labels=[1, 2, 3],
                    average="macro",
                    zero_division=0
                )
            })

group_results = pd.DataFrame(group_rows)

group_results.to_csv(
    "unseen_size_load_results.csv",
    index=False
)

# =========================================
# 11. RECORDING-LEVEL CLASSIFICATION
# =========================================

recording_rows = []

for file_id, group in output.groupby(
    "recording_id"
):

    actual = int(
        group["actual_label"].iloc[0]
    )

    for name, column in [
        ("Random Forest", "rf_prediction"),
        (
            "CUDA Logistic Regression",
            "cuda_lr_prediction"
        )
    ]:

        predictions = group[
            column
        ].to_numpy()

        votes = np.bincount(
            predictions,
            minlength=4
        )

        majority = int(
            np.argmax(votes)
        )

        recording_rows.append({
            "model": name,
            "recording_id": file_id,
            "defect_size_inch":
                group["defect_size_inch"].iloc[0],
            "motor_load_hp":
                group["motor_load_hp"].iloc[0],
            "actual_label": actual,
            "majority_prediction": majority,
            "correct": majority == actual,
            "window_accuracy":
                np.mean(predictions == actual)
        })

recording_results = pd.DataFrame(
    recording_rows
)

recording_results.to_csv(
    "unseen_recording_results.csv",
    index=False
)

print("\nRECORDING-LEVEL RESULTS")

print(
    recording_results.groupby(
        "model"
    )["correct"].agg(
        ["sum", "count", "mean"]
    )
)

# =========================================
# 12. CONFUSION MATRICES
# =========================================

fig, axes = plt.subplots(
    1, 2, figsize=(14, 6)
)

for ax, name, predictions in [
    (
        axes[0],
        "Random Forest",
        rf_predictions
    ),
    (
        axes[1],
        "CUDA Logistic Regression",
        gpu_predictions
    )
]:

    cm = confusion_matrix(
        y,
        predictions,
        labels=[0, 1, 2, 3]
    )

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "Healthy",
            "Inner",
            "Ball",
            "Outer"
        ]
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(name)

fig.suptitle(
    "Unseen Bearing Defect Size Classification"
)

plt.tight_layout()

plt.savefig(
    "unseen_confusion_matrices.png",
    dpi=160
)

plt.close()

# =========================================
# 13. DEFECT SIZE COMPARISON GRAPH
# =========================================

plot_rows = []

for name, predictions in models.items():

    for size in [0.014, 0.021]:

        mask = (
            metadata["defect_size_inch"]
            .to_numpy() == size
        )

        plot_rows.append({
            "model": name,
            "defect_size": f"{size:.3f} inch",
            "accuracy": accuracy_score(
                y[mask],
                predictions[mask]
            ) * 100
        })

plot_data = pd.DataFrame(
    plot_rows
).pivot(
    index="defect_size",
    columns="model",
    values="accuracy"
)

ax = plot_data.plot(
    kind="bar",
    figsize=(11, 6)
)

ax.set_title(
    "Classification on Unseen Defect Sizes"
)

ax.set_ylabel("Accuracy (%)")
ax.set_xlabel("Bearing defect diameter")
ax.set_ylim(0, 105)
ax.grid(axis="y", alpha=0.25)

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    "unseen_defect_size_comparison.png",
    dpi=160
)

plt.close()

# =========================================
# 14. ENSURE MODELS REMAIN UNCHANGED
# =========================================

hashes_after = model_hashes()

assert hashes_before == hashes_after

print("\nFrozen model integrity: PASS")

print("\nPROCESSING TIMES")

print(
    "CPU feature extraction + LR:",
    f"{cpu_ms:.3f} ms"
)

print(
    "Random Forest inference only:",
    f"{rf_ms:.3f} ms"
)

print(
    "GPU-assisted pipeline:",
    f"{gpu_ms:.3f} ms"
)

print("\nSaved unseen_predictions.csv")
print("Saved unseen_model_summary.csv")
print("Saved unseen_size_load_results.csv")
print("Saved unseen_recording_results.csv")
print("Saved unseen_confusion_matrices.png")
print("Saved unseen_defect_size_comparison.png")

print("\nUNSEEN DATASET EVALUATION COMPLETE")
