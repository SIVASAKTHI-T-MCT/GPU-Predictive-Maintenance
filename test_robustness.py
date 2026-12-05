
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score
from sklearn.base import clone

N = 4096
EPS = 1e-20

# =====================================
# LOAD ORIGINAL SIGNALS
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
    metadata["window_id"],
    np.arange(len(signals))
)

assert np.isfinite(signals).all()

y = metadata["label"].to_numpy()
groups = metadata["motor_load_hp"].to_numpy()

recordings = metadata["recording_id"].to_numpy()

rng = np.random.default_rng(42)


# =====================================
# RECOMPUTE TIME-DOMAIN FEATURES
# =====================================

def extract_features(x):

    mean = np.mean(x, axis=1)

    energy = np.sum(x ** 2, axis=1)

    rms = np.sqrt(energy / N)

    centered = x - mean[:, None]

    variance = np.mean(
        centered ** 2, axis=1
    )

    stddev = np.sqrt(variance)

    peak = np.max(
        np.abs(x), axis=1
    )

    crest = np.divide(
        peak,
        rms,
        out=np.zeros_like(peak),
        where=rms > 0
    )

    fourth = np.mean(
        centered ** 4, axis=1
    )

    kurtosis = np.divide(
        fourth,
        variance ** 2,
        out=np.zeros_like(fourth),
        where=variance > 0
    )

    return np.column_stack([
        mean,
        rms,
        stddev,
        peak,
        crest,
        kurtosis,
        energy
    ])


# =====================================
# ADD CONTROLLED GAUSSIAN NOISE
# =====================================

def add_noise(x, snr_db, rng):

    centered = x - x.mean(
        axis=1, keepdims=True
    )

    signal_power = np.mean(
        centered ** 2,
        axis=1,
        keepdims=True
    )

    noise_power = (
        signal_power /
        (10 ** (snr_db / 10))
    )

    noise = rng.normal(
        0.0, 1.0, size=x.shape
    )

    noise -= noise.mean(
        axis=1, keepdims=True
    )

    measured_power = np.mean(
        noise ** 2,
        axis=1,
        keepdims=True
    )

    noise *= np.sqrt(
        noise_power /
        np.maximum(measured_power, EPS)
    )

    return x + noise


# =====================================
# VALIDATE REFERENCE FEATURES
# =====================================

X = extract_features(signals)

reference = pd.read_csv(
    "cpu_features.csv"
)

columns = [
    "mean",
    "rms",
    "stddev",
    "peak",
    "crest_factor",
    "kurtosis",
    "energy"
]

assert np.array_equal(
    reference["window_id"],
    metadata["window_id"]
)

assert np.allclose(
    X,
    reference[columns].to_numpy(),
    rtol=1e-8,
    atol=1e-10
)

print("Reference feature validation: PASS")


# =====================================
# DEFINE MODELS
# =====================================

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),

        ("classifier", LogisticRegression(
            max_iter=3000,
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}


# =====================================
# ROBUSTNESS TEST CONFIGURATIONS
# =====================================

experiments = [
    ("Clean", None, 1.0),

    ("SNR 30 dB", 30, 1.0),
    ("SNR 20 dB", 20, 1.0),
    ("SNR 10 dB", 10, 1.0),
    ("SNR 5 dB", 5, 1.0),
    ("SNR 0 dB", 0, 1.0),

    ("Gain 0.5x", None, 0.5),
    ("Gain 1.5x", None, 1.5),
    ("Gain 2x", None, 2.0)
]

REPEATS = 5

results = []

logo = LeaveOneGroupOut()

splits = list(
    logo.split(X, y, groups=groups)
)


# =====================================
# TRAIN AND TEST
# =====================================

for fold, (train_idx, test_idx) in enumerate(
    splits, start=1
):

    assert set(
        recordings[train_idx]
    ).isdisjoint(
        recordings[test_idx]
    )

    load = groups[test_idx][0]

    print("\n" + "=" * 65)
    print("TEST MOTOR LOAD:", load, "HP")
    print("=" * 65)

    trained = {}

    # Train only using clean training data
    for name, estimator in models.items():

        model = clone(estimator)

        model.fit(
            X[train_idx],
            y[train_idx]
        )

        trained[name] = model

    # Disturb only held-out test signals
    for experiment, snr, gain in experiments:

        repeats = REPEATS if snr is not None else 1

        for repeat in range(repeats):

            test_signals = (
                signals[test_idx].copy() * gain
            )

            if snr is not None:

                test_signals = add_noise(
                    test_signals,
                    snr,
                    rng
                )

            X_test = extract_features(
                test_signals
            )

            # Both models receive identical signals
            for name, model in trained.items():

                predictions = model.predict(
                    X_test
                )

                accuracy = accuracy_score(
                    y[test_idx],
                    predictions
                )

                f1 = f1_score(
                    y[test_idx],
                    predictions,
                    labels=[0, 1, 2, 3],
                    average="macro",
                    zero_division=0
                )

                results.append({
                    "model": name,
                    "experiment": experiment,
                    "test_load_hp": load,
                    "repeat": repeat + 1,
                    "accuracy": accuracy,
                    "macro_f1": f1
                })


# =====================================
# SUMMARIZE RESULTS
# =====================================

results = pd.DataFrame(results)

results.to_csv(
    "robustness_fold_results.csv",
    index=False
)

# Average noise repetitions within each fold
fold_average = results.groupby(
    ["model", "experiment", "test_load_hp"]
)[["accuracy", "macro_f1"]].mean().reset_index()

# Give each held-out load equal weight
summary = fold_average.groupby(
    ["model", "experiment"]
).agg(
    mean_accuracy=("accuracy", "mean"),
    mean_macro_f1=("macro_f1", "mean"),
    worst_load_f1=("macro_f1", "min")
).reset_index()

summary.to_csv(
    "robustness_summary.csv",
    index=False
)

print("\n" + "=" * 75)
print("FINAL ROBUSTNESS RESULTS")
print("=" * 75)

print(summary.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))


# =====================================
# NOISE ROBUSTNESS GRAPH
# =====================================

snr_order = [
    "Clean",
    "SNR 30 dB",
    "SNR 20 dB",
    "SNR 10 dB",
    "SNR 5 dB",
    "SNR 0 dB"
]

noise = summary[
    summary["experiment"].isin(snr_order)
].pivot(
    index="experiment",
    columns="model",
    values="mean_macro_f1"
).reindex(snr_order)

ax = (noise * 100).plot(
    marker="o",
    linewidth=2,
    figsize=(10, 6)
)

ax.set_title(
    "Bearing Fault Classification - Noise Robustness"
)

ax.set_ylabel("Mean macro F1 (%)")
ax.set_xlabel("Noise condition")
ax.set_ylim(0, 105)
ax.grid(alpha=0.25)

plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    "ml_noise_robustness.png",
    dpi=160
)

plt.close()


# =====================================
# GAIN ROBUSTNESS GRAPH
# =====================================

gain_order = [
    "Gain 0.5x",
    "Clean",
    "Gain 1.5x",
    "Gain 2x"
]

gain = summary[
    summary["experiment"].isin(gain_order)
].pivot(
    index="experiment",
    columns="model",
    values="mean_macro_f1"
).reindex(gain_order)

ax = (gain * 100).plot(
    marker="o",
    linewidth=2,
    figsize=(10, 6)
)

ax.set_title(
    "Bearing Fault Classification - Gain Robustness"
)

ax.set_ylabel("Mean macro F1 (%)")
ax.set_xlabel("Signal amplitude variation")
ax.set_ylim(0, 105)
ax.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    "ml_gain_robustness.png",
    dpi=160
)

plt.close()

print("\nSaved robustness_fold_results.csv")
print("Saved robustness_summary.csv")
print("Saved ml_noise_robustness.png")
print("Saved ml_gain_robustness.png")

print("\nROBUSTNESS EVALUATION COMPLETE")
