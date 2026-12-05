
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

N = 4096
FS = 12000
BINS = N // 2 + 1
EPS = 1e-20

# Load GPU FFT amplitude spectra
spectra = np.fromfile(
    "gpu_fft_amplitudes.bin",
    dtype="<f4"
).reshape(-1, BINS).astype(np.float64)

frequency = np.fft.rfftfreq(
    N, d=1 / FS
)

metadata = pd.read_csv(
    "data/processed/metadata.csv"
)

assert len(metadata) == len(spectra)

assert np.array_equal(
    metadata["window_id"].to_numpy(),
    np.arange(len(spectra))
)

assert np.isfinite(spectra).all()
assert (spectra >= 0).all()

rows = []

bands = [
    (0, 500),
    (500, 1000),
    (1000, 2000),
    (2000, 3000),
    (3000, 4000),
    (4000, 6000)
]

for window_id, spectrum in enumerate(spectra):

    amplitude = spectrum.copy()

    # Exclude DC component
    amplitude[0] = 0.0

    # Squared-amplitude spectral weights
    power = amplitude ** 2

    # Correct one-sided interior-bin weighting
    power[1:-1] *= 0.5

    total_power = power.sum()

    probability = power / max(
        total_power, EPS
    )

    peak_index = np.argmax(
        amplitude[1:]
    ) + 1

    dominant_frequency = (
        frequency[peak_index]
        if total_power > EPS else 0.0
    )

    dominant_amplitude = amplitude[
        peak_index
    ]

    centroid = np.sum(
        frequency * probability
    )

    spread = np.sqrt(
        np.sum(
            (frequency - centroid) ** 2
            * probability
        )
    )

    nonzero = probability > 0

    entropy = -np.sum(
        probability[nonzero]
        * np.log2(probability[nonzero])
    )

    entropy /= np.log2(BINS - 1)

    rms_frequency = np.sqrt(
        np.sum(
            frequency ** 2 * probability
        )
    )

    non_dc_power = power[1:]

    flatness = (
        np.exp(
            np.mean(
                np.log(non_dc_power + EPS)
            )
        )
        / (np.mean(non_dc_power) + EPS)
        if total_power > EPS else 0.0
    )

    features = {
        "window_id": window_id,
        "dominant_frequency": dominant_frequency,
        "dominant_amplitude": dominant_amplitude,
        "spectral_centroid": centroid,
        "spectral_spread": spread,
        "spectral_entropy": entropy,
        "spectral_rms_frequency": rms_frequency,
        "spectral_flatness": flatness,
        "spectral_power": total_power
    }

    # Normalized band power fractions
    for low, high in bands:

        if high == FS / 2:
            mask = (
                (frequency >= low)
                & (frequency <= high)
            )
        else:
            mask = (
                (frequency >= low)
                & (frequency < high)
            )

        band_power = power[mask].sum()

        features[
            f"band_{low}_{high}_ratio"
        ] = band_power / max(
            total_power, EPS
        )

    rows.append(features)


spectral = pd.DataFrame(rows)

assert np.isfinite(
    spectral.to_numpy()
).all()

spectral.to_csv(
    "spectral_features.csv",
    index=False
)

# Validate normalized band power
band_columns = [
    f"band_{low}_{high}_ratio"
    for low, high in bands
]

band_sum = spectral[
    band_columns
].sum(axis=1)

active = spectral["spectral_power"] > EPS

assert np.allclose(
    band_sum[active],
    1.0,
    atol=1e-8
)

print("=" * 65)
print("SPECTRAL FEATURE EXTRACTION")
print("=" * 65)

print("Windows:", len(spectral))
print(
    "Spectral features:",
    len(spectral.columns) - 1
)

print("All values finite: PASS")
print("Band power validation: PASS")

print("\nFIRST WINDOW FEATURES")
print(spectral.iloc[0].to_string())

# Combine with optimized GPU time-domain features
time_features = pd.read_csv(
    "gpu_optimized_features.csv"
)

assert np.array_equal(
    time_features["window_id"],
    spectral["window_id"]
)

combined = time_features.merge(
    spectral,
    on="window_id",
    validate="one_to_one"
)

feature_columns = [
    c for c in combined.columns
    if c != "window_id"
]

combined = combined.merge(
    metadata[
        [
            "window_id",
            "recording_id",
            "label",
            "condition",
            "motor_load_hp",
            "rpm"
        ]
    ],
    on="window_id",
    validate="one_to_one"
)

assert len(combined) == len(metadata)
assert len(feature_columns) == 21

combined.to_csv(
    "combined_features.csv",
    index=False
)

print("\nCOMBINED FEATURE DATASET")

print("Windows:", len(combined))
print("Time-domain features: 7")
print("Frequency-domain features: 14")
print("Total input features:", len(feature_columns))

print("\nClass distribution:")

print(
    combined["condition"].value_counts()
)

# Compare average band power across classes
band_summary = combined.groupby(
    "condition"
)[band_columns].mean()

band_summary.to_csv(
    "spectral_band_summary.csv"
)

ax = band_summary.T.plot(
    kind="bar",
    figsize=(14, 6)
)

ax.set_title(
    "Bearing Conditions - Mean Spectral Band Power"
)

ax.set_ylabel(
    "Normalized spectral power"
)

ax.set_xlabel("Frequency band (Hz)")

ax.set_xticklabels(
    [
        f"{low}-{high}"
        for low, high in bands
    ],
    rotation=30
)

ax.grid(
    axis="y",
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    "spectral_band_comparison.png",
    dpi=160
)

plt.close()

print("\nSaved spectral_features.csv")
print("Saved combined_features.csv")
print("Saved spectral_band_summary.csv")
print("Saved spectral_band_comparison.png")

print("\nFEATURE EXTRACTION COMPLETE")
