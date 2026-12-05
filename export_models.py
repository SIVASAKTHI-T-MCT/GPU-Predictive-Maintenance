
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from feature_pipeline import (
    extract_features,
    add_noise
)

N = 4096
FS = 12000

rng = np.random.default_rng(42)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# =====================================
# 1. LOAD DEVELOPMENT DATASET
# =====================================

signals = np.fromfile(
    "data/processed/vibration_windows.bin",
    dtype="<f4"
).reshape(-1, N).astype(np.float64)

metadata = pd.read_csv(
    "data/processed/metadata.csv"
)

assert len(signals) == len(metadata)

assert np.array_equal(
    metadata["window_id"].to_numpy(),
    np.arange(len(signals))
)

rpm = metadata["rpm"].to_numpy()
y = metadata["label"].to_numpy()

reference = pd.read_csv(
    "final_features.csv"
)

metadata_columns = [
    "window_id",
    "recording_id",
    "label",
    "condition",
    "motor_load_hp",
    "rpm"
]

feature_names = [
    c for c in reference.columns
    if c not in metadata_columns
]

assert len(feature_names) == 33

print("=" * 65)
print("FINAL MODEL TRAINING AND EXPORT")
print("=" * 65)

# =====================================
# 2. NORMALIZED FEATURE EXTRACTION
# =====================================

X_clean = extract_features(
    signals,
    rpm,
    normalize=True
)

feature_batches = [X_clean]
label_batches = [y]

# =====================================
# 3. TRAINING DATA AUGMENTATION
# =====================================

for snr in [30, 20, 10, 5, 0]:

    noisy = add_noise(
        signals,
        snr,
        rng
    )

    X_noisy = extract_features(
        noisy,
        rpm,
        normalize=True
    )

    feature_batches.append(X_noisy)
    label_batches.append(y.copy())

    print(
        f"Added augmented samples "
        f"at SNR {snr} dB"
    )

X_train = np.vstack(feature_batches)
y_train = np.concatenate(label_batches)

assert np.isfinite(X_train).all()

print("\nOriginal windows:", len(X_clean))
print("Training feature vectors:", len(X_train))
print("Input dimensions:", X_train.shape[1])

# =====================================
# 4. TRAIN RANDOM FOREST
# =====================================

rf = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

joblib.dump(
    rf,
    MODEL_DIR / "random_forest.joblib"
)

print("\nRandom Forest training complete")

# =====================================
# 5. TRAIN LOGISTIC REGRESSION
# =====================================

lr = Pipeline([
    ("scaler", StandardScaler()),

    ("classifier", LogisticRegression(
        max_iter=3000,
        random_state=42
    ))
])

lr.fit(X_train, y_train)

joblib.dump(
    lr,
    MODEL_DIR / "logistic_regression.joblib"
)

print("Logistic Regression training complete")

# =====================================
# 6. EXPORT LOGISTIC MODEL PARAMETERS
# =====================================

scaler = lr.named_steps["scaler"]
classifier = lr.named_steps["classifier"]

weights = classifier.coef_
bias = classifier.intercept_

assert weights.shape == (4, 33)
assert bias.shape == (4,)

# Fold standardization into weights and bias:
#
# W * ((x - mean) / scale) + b
#
# becomes:
#
# W_effective * x + b_effective

effective_weights = (
    weights / scaler.scale_[None, :]
)

effective_bias = (
    bias - effective_weights @ scaler.mean_
)

# =====================================
# 7. VALIDATE PARAMETER FOLDING
# =====================================

original_logits = lr.decision_function(
    X_clean
)

exported_logits = (
    X_clean @ effective_weights.T
    + effective_bias
)

assert np.allclose(
    original_logits,
    exported_logits,
    rtol=1e-8,
    atol=1e-8
)

pred_original = lr.predict(X_clean)

pred_exported = classifier.classes_[
    np.argmax(exported_logits, axis=1)
]

assert np.array_equal(
    pred_original,
    pred_exported
)

print("Parameter folding validation: PASS")

# =====================================
# 8. VALIDATE FP32 EXPORT
# =====================================

X_fp32 = X_clean.astype(np.float32)

W_fp32 = effective_weights.astype(
    np.float32
)

b_fp32 = effective_bias.astype(
    np.float32
)

logits_fp32 = (
    X_fp32 @ W_fp32.T + b_fp32
)

pred_fp32 = classifier.classes_[
    np.argmax(logits_fp32, axis=1)
]

agreement = np.mean(
    pred_fp32 == pred_original
)

max_logit_error = np.max(
    np.abs(
        logits_fp32 - original_logits
    )
)

print(
    "FP32 prediction agreement:",
    agreement * 100, "%"
)

print(
    "FP32 maximum logit error:",
    max_logit_error
)

assert np.array_equal(
    pred_fp32,
    pred_original
), "FP32 prediction mismatch"

# =====================================
# 9. EXPORT CUDA PARAMETERS
# =====================================

W_fp32.astype("<f4").tofile(
    MODEL_DIR / "lr_weights.bin"
)

b_fp32.astype("<f4").tofile(
    MODEL_DIR / "lr_bias.bin"
)

classifier.classes_.astype("<i4").tofile(
    MODEL_DIR / "lr_classes.bin"
)

np.savetxt(
    MODEL_DIR / "lr_weights.csv",
    W_fp32,
    delimiter=","
)

np.savetxt(
    MODEL_DIR / "lr_bias.csv",
    b_fp32,
    delimiter=","
)

# =====================================
# 10. EXPORT MODEL CONFIGURATION
# =====================================

config = {
    "window_size": N,
    "sampling_rate": FS,
    "normalization": "per_window_rms",
    "feature_count": 33,

    "feature_names": feature_names,

    "class_count": 4,

    "classes": {
        "0": "Healthy",
        "1": "Inner Race Fault",
        "2": "Ball Fault",
        "3": "Outer Race Fault"
    },

    "augmentation_snr_db": [
        30, 20, 10, 5, 0
    ],

    "training_windows": len(X_clean),
    "augmented_training_rows": len(X_train),

    "weights_shape": [4, 33],
    "weights_dtype": "float32_le",

    "standardization_folded": True,

    "independent_test_performed": False,

    "healthy_sampling_rate_verified": False
}

with open(
    MODEL_DIR / "model_config.json",
    "w"
) as file:

    json.dump(
        config,
        file,
        indent=4
    )

# =====================================
# 11. EXPORT INFERENCE TEST FIXTURE
# =====================================

X_fp32.astype("<f4").tofile(
    MODEL_DIR / "test_features.bin"
)

pred_original.astype("<i4").tofile(
    MODEL_DIR / "expected_predictions.bin"
)

probabilities = lr.predict_proba(
    X_clean
)

probabilities.astype("<f4").tofile(
    MODEL_DIR / "expected_probabilities.bin"
)

fixture = pd.DataFrame({
    "window_id": metadata["window_id"],
    "actual_label": y,
    "lr_prediction": pred_original,
    "rf_prediction": rf.predict(X_clean),

    "lr_max_probability":
        probabilities.max(axis=1)
})

fixture.to_csv(
    MODEL_DIR / "inference_reference.csv",
    index=False
)

print("\nMODEL EXPORT SUMMARY")

print("Logistic weights:", weights.shape)
print("Bias values:", bias.shape)

print(
    "CUDA weight bytes:",
    W_fp32.nbytes
)

print(
    "CUDA bias bytes:",
    b_fp32.nbytes
)

print(
    "Total weight + bias bytes:",
    W_fp32.nbytes + b_fp32.nbytes
)

print("\nExported files:")

for path in sorted(MODEL_DIR.iterdir()):

    print(
        f"{path.name:35s} "
        f"{path.stat().st_size:10d} bytes"
    )

print("\nFINAL MODEL EXPORT COMPLETE")

print(
    "Note: exported test fixtures verify "
    "implementation agreement, not "
    "independent classification accuracy."
)
