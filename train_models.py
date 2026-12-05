
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier
)

from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.base import clone


# ==========================================
# 1. LOAD FEATURE DATASET
# ==========================================

df = pd.read_csv("final_features.csv")

metadata_columns = [
    "window_id",
    "recording_id",
    "label",
    "condition",
    "motor_load_hp",
    "rpm"
]

feature_columns = [
    c for c in df.columns
    if c not in metadata_columns
]

X = df[feature_columns].to_numpy(
    dtype=np.float64
)

y = df["label"].to_numpy()

groups = df["motor_load_hp"].to_numpy()

recordings = df["recording_id"].to_numpy()

class_names = [
    "Healthy",
    "Inner Race",
    "Ball Fault",
    "Outer Race"
]

labels = [0, 1, 2, 3]

assert X.shape == (450, 33)
assert np.isfinite(X).all()
assert set(np.unique(y)) == set(labels)

assert df["window_id"].is_unique

assert df.groupby("recording_id")[
    "motor_load_hp"
].nunique().eq(1).all()

print("=" * 70)
print("BEARING FAULT CLASSIFICATION")
print("=" * 70)

print("Samples:", len(X))
print("Features:", X.shape[1])
print("Classes:", len(class_names))
print("Recordings:", len(np.unique(recordings)))
print("Motor loads:", np.unique(groups))


# ==========================================
# 2. DEFINE ML MODELS
# ==========================================

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=3000,
            random_state=42
        ))
    ]),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=10,
            gamma="scale"
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    ),

    "MLP Neural Network": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="lbfgs",
            max_iter=2000,
            random_state=42
        ))
    ])
}


# ==========================================
# 3. GROUP-AWARE CROSS VALIDATION
# ==========================================

logo = LeaveOneGroupOut()

splits = list(
    logo.split(X, y, groups=groups)
)

summary_rows = []
fold_rows = []
prediction_rows = []

all_predictions = {}


for model_name, estimator in models.items():

    print("\n" + "=" * 70)
    print("MODEL:", model_name)
    print("=" * 70)

    predictions = np.full(
        len(y), -1, dtype=int
    )

    fold_accuracies = []
    fold_f1_scores = []

    for fold, (train_idx, test_idx) in enumerate(
        splits, start=1
    ):

        test_load = groups[test_idx][0]

        # Prevent recording leakage
        train_recordings = set(
            recordings[train_idx]
        )

        test_recordings = set(
            recordings[test_idx]
        )

        assert train_recordings.isdisjoint(
            test_recordings
        )

        assert set(y[train_idx]) == set(labels)
        assert set(y[test_idx]) == set(labels)

        # Fresh model for each fold
        model = clone(estimator)

        model.fit(
            X[train_idx],
            y[train_idx]
        )

        pred = model.predict(
            X[test_idx]
        )

        predictions[test_idx] = pred

        accuracy = accuracy_score(
            y[test_idx], pred
        )

        macro_f1 = f1_score(
            y[test_idx],
            pred,
            labels=labels,
            average="macro",
            zero_division=0
        )

        fold_accuracies.append(accuracy)
        fold_f1_scores.append(macro_f1)

        fold_rows.append({
            "model": model_name,
            "fold": fold,
            "test_motor_load_hp": test_load,
            "train_windows": len(train_idx),
            "test_windows": len(test_idx),
            "accuracy": accuracy,
            "macro_f1": macro_f1
        })

        print(
            f"Fold {fold} | "
            f"Test load: {test_load} HP | "
            f"Train: {len(train_idx)} | "
            f"Test: {len(test_idx)} | "
            f"Accuracy: {accuracy:.4f} | "
            f"F1: {macro_f1:.4f}"
        )

    assert (predictions >= 0).all()

    all_predictions[model_name] = predictions

    summary = {
        "model": model_name,

        "accuracy":
            accuracy_score(y, predictions),

        "balanced_accuracy":
            balanced_accuracy_score(
                y, predictions
            ),

        "macro_precision":
            precision_score(
                y, predictions,
                labels=labels,
                average="macro",
                zero_division=0
            ),

        "macro_recall":
            recall_score(
                y, predictions,
                labels=labels,
                average="macro",
                zero_division=0
            ),

        "macro_f1":
            f1_score(
                y, predictions,
                labels=labels,
                average="macro",
                zero_division=0
            ),

        "mean_fold_accuracy":
            np.mean(fold_accuracies),

        "std_fold_accuracy":
            np.std(fold_accuracies),

        "mean_fold_f1":
            np.mean(fold_f1_scores)
    }

    summary_rows.append(summary)

    for i, prediction in enumerate(predictions):

        prediction_rows.append({
            "model": model_name,
            "window_id": df.loc[i, "window_id"],
            "recording_id": recordings[i],
            "motor_load_hp": groups[i],
            "actual_label": y[i],
            "predicted_label": prediction
        })


# ==========================================
# 4. MODEL COMPARISON
# ==========================================

results = pd.DataFrame(
    summary_rows
).sort_values(
    "mean_fold_f1",
    ascending=False
)

results.to_csv(
    "ml_model_comparison.csv",
    index=False
)

pd.DataFrame(fold_rows).to_csv(
    "ml_fold_results.csv",
    index=False
)

pd.DataFrame(prediction_rows).to_csv(
    "ml_predictions.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

print(
    results.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

best_model = results.iloc[0]["model"]

print("\nLeading model:", best_model)


# ==========================================
# 5. CONFUSION MATRIX
# ==========================================

best_predictions = all_predictions[
    best_model
]

cm = confusion_matrix(
    y,
    best_predictions,
    labels=labels
)

print("\nCONFUSION MATRIX")
print(cm)

fig, ax = plt.subplots(
    figsize=(8, 7)
)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
).plot(
    ax=ax,
    cmap="Blues",
    colorbar=False
)

ax.set_title(
    f"{best_model}\n"
    "Held-Out Motor Load Predictions"
)

plt.tight_layout()

plt.savefig(
    "ml_confusion_matrix.png",
    dpi=160
)

plt.close()


# ==========================================
# 6. MODEL PERFORMANCE GRAPH
# ==========================================

plot_data = results.set_index(
    "model"
)[[
    "accuracy",
    "balanced_accuracy",
    "macro_f1"
]] * 100

ax = plot_data.plot(
    kind="bar",
    figsize=(13, 6)
)

ax.set_title(
    "Bearing Fault Classification - "
    "Motor Load Cross Validation"
)

ax.set_ylabel("Performance (%)")
ax.set_ylim(0, 105)
ax.grid(axis="y", alpha=0.25)

plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    "ml_model_comparison.png",
    dpi=160
)

plt.close()


# ==========================================
# 7. FEATURE ABLATION EXPERIMENT
# ==========================================

# Compare whether frequency and envelope
# features improve fault classification.

feature_sets = {
    "Time only": feature_columns[:7],

    "Time + FFT": feature_columns[:21],

    "Time + FFT + Envelope":
        feature_columns
}

ablation_rows = []

for name, columns in feature_sets.items():

    subset = df[columns].to_numpy(
        dtype=np.float64
    )

    fold_scores = []

    for train_idx, test_idx in splits:

        model = clone(
            models["Random Forest"]
        )

        model.fit(
            subset[train_idx],
            y[train_idx]
        )

        pred = model.predict(
            subset[test_idx]
        )

        fold_scores.append(
            f1_score(
                y[test_idx],
                pred,
                labels=labels,
                average="macro",
                zero_division=0
            )
        )

    ablation_rows.append({
        "feature_set": name,
        "features": len(columns),
        "mean_macro_f1": np.mean(fold_scores),
        "std_macro_f1": np.std(fold_scores)
    })

ablation = pd.DataFrame(ablation_rows)

ablation.to_csv(
    "ml_feature_ablation.csv",
    index=False
)

print("\nFEATURE ABLATION RESULTS")
print(ablation.to_string(index=False))

print("\nSaved ml_model_comparison.csv")
print("Saved ml_fold_results.csv")
print("Saved ml_predictions.csv")
print("Saved ml_confusion_matrix.png")
print("Saved ml_model_comparison.png")
print("Saved ml_feature_ablation.csv")

print("\nML MODEL EVALUATION COMPLETE")
