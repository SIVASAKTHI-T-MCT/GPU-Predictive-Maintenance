
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import LeaveOneGroupOut

from sklearn.metrics import (
    accuracy_score,
    f1_score
)

from feature_pipeline import (
    extract_features,
    add_noise
)

N = 4096

rng = np.random.default_rng(42)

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

y = metadata["label"].to_numpy()

rpm = metadata["rpm"].to_numpy()

groups = metadata["motor_load_hp"].to_numpy()

recordings = metadata["recording_id"].to_numpy()

# =====================================
# EXTRACT CLEAN FEATURES
# =====================================

raw = extract_features(
    signals,
    rpm,
    normalize=False
)

normalized = extract_features(
    signals,
    rpm,
    normalize=True
)

print("Raw feature shape:", raw.shape)
print("Normalized feature shape:", normalized.shape)

# Validate feature implementation
reference = pd.read_csv("final_features.csv")

metadata_columns = [
    "window_id",
    "recording_id",
    "label",
    "condition",
    "motor_load_hp",
    "rpm"
]

feature_columns = [
    c for c in reference.columns
    if c not in metadata_columns
]

assert len(feature_columns) == 33

assert np.array_equal(
    reference["window_id"],
    metadata["window_id"]
)

reference_values = reference[
    feature_columns
].to_numpy()

assert np.allclose(
    raw[:, :7],
    reference_values[:, :7],
    rtol=1e-5,
    atol=1e-7
), "Time-domain validation failed"

assert np.allclose(
    raw[:, 21:],
    reference_values[:, 21:],
    rtol=1e-8,
    atol=1e-10
), "Envelope validation failed"

# Report CPU/GPU spectral differences
spectral_error = np.max(
    np.abs(
        raw[:, 7:21]
        - reference_values[:, 7:21]
    ),
    axis=0
)

print("Time and envelope validation: PASS")

print("\nSpectral reference differences:")

for name, error in zip(
    feature_columns[7:21],
    spectral_error
):
    print(f"{name:30s}: {error:.6e}")

# Verify gain invariance
scaled = extract_features(
    signals * 2.0,
    rpm,
    normalize=True
)

assert np.allclose(
    normalized,
    scaled,
    rtol=1e-7,
    atol=1e-9
)

print("\nGain invariance validation: PASS")


# =====================================
# MODEL CONFIGURATIONS
# =====================================

estimators = {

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

configurations = {
    "Raw 7": {
        "normalized": False,
        "features": 7,
        "augment": False
    },

    "Raw 33": {
        "normalized": False,
        "features": 33,
        "augment": False
    },

    "Normalized 33": {
        "normalized": True,
        "features": 33,
        "augment": False
    },

    "Normalized 33 + Augmentation": {
        "normalized": True,
        "features": 33,
        "augment": True
    }
}

experiments = [
    ("Clean", None, 1.0),

    ("SNR 30 dB", 30, 1.0),
    ("SNR 20 dB", 20, 1.0),
    ("SNR 10 dB", 10, 1.0),
    ("SNR 5 dB", 5, 1.0),
    ("SNR 0 dB", 0, 1.0),

    ("Gain 0.5x", None, 0.5),
    ("Gain 1.5x", None, 1.5),
    ("Gain 2x", None, 2.0),

    ("Combined disturbance", 5, 2.0)
]

REPEATS = 5

results = []

logo = LeaveOneGroupOut()

splits = list(
    logo.split(raw, y, groups=groups)
)


# =====================================
# CROSS VALIDATION
# =====================================

for train_idx, test_idx in splits:

    load = groups[test_idx][0]

    assert set(
        recordings[train_idx]
    ).isdisjoint(
        recordings[test_idx]
    )

    print("\n" + "=" * 60)
    print("HELD-OUT MOTOR LOAD:", load, "HP")
    print("=" * 60)

    # Augmentation is performed ONLY
    # on training recordings.
    train_signals = signals[train_idx]

    train_rpm = rpm[train_idx]

    train_labels = y[train_idx]

    augmented_features = [
        normalized[train_idx]
    ]

    augmented_labels = [
        train_labels
    ]

    for snr in [30, 20, 10, 5, 0]:

        disturbed = add_noise(
            train_signals,
            snr,
            rng
        )

        augmented_features.append(
            extract_features(
                disturbed,
                train_rpm,
                normalize=True
            )
        )

        augmented_labels.append(
            train_labels
        )

    X_augmented = np.vstack(
        augmented_features
    )

    y_augmented = np.concatenate(
        augmented_labels
    )

    trained = {}

    # Train all configurations
    for config_name, config in configurations.items():

        count = config["features"]

        if config["augment"]:

            X_train = X_augmented
            y_train = y_augmented

        elif config["normalized"]:

            X_train = normalized[
                train_idx, :count
            ]

            y_train = train_labels

        else:

            X_train = raw[
                train_idx, :count
            ]

            y_train = train_labels

        for model_name, estimator in estimators.items():

            model = clone(estimator)

            model.fit(
                X_train,
                y_train
            )

            trained[
                (config_name, model_name)
            ] = model

    # Evaluate identical disturbances
    # for every model.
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

            X_raw = extract_features(
                test_signals,
                rpm[test_idx],
                normalize=False
            )

            X_norm = extract_features(
                test_signals,
                rpm[test_idx],
                normalize=True
            )

            for key, model in trained.items():

                config_name, model_name = key

                config = configurations[config_name]

                count = config["features"]

                X_test = (
                    X_norm
                    if config["normalized"]
                    else X_raw
                )

                pred = model.predict(
                    X_test[:, :count]
                )

                results.append({
                    "configuration": config_name,
                    "model": model_name,
                    "experiment": experiment,
                    "test_load_hp": load,
                    "repeat": repeat + 1,

                    "accuracy": accuracy_score(
                        y[test_idx], pred
                    ),

                    "macro_f1": f1_score(
                        y[test_idx],
                        pred,
                        labels=[0, 1, 2, 3],
                        average="macro",
                        zero_division=0
                    )
                })

        print("Completed:", experiment)


# =====================================
# SUMMARIZE RESULTS
# =====================================

results = pd.DataFrame(results)

results.to_csv(
    "robust_model_fold_results.csv",
    index=False
)

fold_average = results.groupby(
    [
        "configuration",
        "model",
        "experiment",
        "test_load_hp"
    ]
)[["accuracy", "macro_f1"]].mean().reset_index()

summary = fold_average.groupby(
    [
        "configuration",
        "model",
        "experiment"
    ]
).agg(
    mean_accuracy=("accuracy", "mean"),
    mean_macro_f1=("macro_f1", "mean"),
    worst_load_f1=("macro_f1", "min")
).reset_index()

summary.to_csv(
    "robust_model_summary.csv",
    index=False
)

# Rank configurations by average
# performance across test conditions.
ranking = summary.groupby(
    ["configuration", "model"]
).agg(
    robustness_score=("mean_macro_f1", "mean"),
    worst_condition_f1=("mean_macro_f1", "min"),
    worst_load_f1=("worst_load_f1", "min")
).reset_index()

ranking = ranking.sort_values(
    "robustness_score",
    ascending=False
)

ranking.to_csv(
    "robust_model_ranking.csv",
    index=False
)

print("\n" + "=" * 75)
print("ROBUST MODEL RANKING")
print("=" * 75)

print(ranking.to_string(
    index=False,
    float_format=lambda x: f"{x:.6f}"
))

print("\nLEADING CONFIGURATION")
print(ranking.iloc[0].to_string())


# =====================================
# PLOT RANDOM FOREST COMPARISONS
# =====================================

rf = summary[
    summary["model"] == "Random Forest"
]

noise_order = [
    "Clean",
    "SNR 30 dB",
    "SNR 20 dB",
    "SNR 10 dB",
    "SNR 5 dB",
    "SNR 0 dB"
]

gain_order = [
    "Gain 0.5x",
    "Clean",
    "Gain 1.5x",
    "Gain 2x"
]

for order, title, filename in [
    (
        noise_order,
        "Improved Noise Robustness",
        "robust_noise_comparison.png"
    ),

    (
        gain_order,
        "Improved Sensor Gain Robustness",
        "robust_gain_comparison.png"
    )
]:

    plot_data = rf[
        rf["experiment"].isin(order)
    ].pivot(
        index="experiment",
        columns="configuration",
        values="mean_macro_f1"
    ).reindex(order)

    ax = (plot_data * 100).plot(
        marker="o",
        linewidth=2,
        figsize=(12, 7)
    )

    ax.set_title(title)

    ax.set_ylabel("Mean Macro F1 (%)")

    ax.set_ylim(0, 105)

    ax.grid(alpha=0.25)

    plt.xticks(rotation=20)

    plt.tight_layout()

    plt.savefig(
        filename,
        dpi=160
    )

    plt.close()

print("\nSaved robust_model_fold_results.csv")
print("Saved robust_model_summary.csv")
print("Saved robust_model_ranking.csv")
print("Saved robust_noise_comparison.png")
print("Saved robust_gain_comparison.png")

print("\nROBUST MODEL EVALUATION COMPLETE")
