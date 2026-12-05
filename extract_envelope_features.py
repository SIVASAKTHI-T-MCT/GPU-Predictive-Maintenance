
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, hilbert

N = 4096
FS = 12000
EPS = 1e-20

# Load processed vibration windows
x = np.fromfile(
    "data/processed/vibration_windows.bin",
    dtype="<f4"
).reshape(-1, N).astype(np.float64)

metadata = pd.read_csv(
    "data/processed/metadata.csv"
)

combined = pd.read_csv(
    "combined_features.csv"
)

assert len(x) == len(metadata) == len(combined)

assert np.array_equal(
    metadata["window_id"],
    np.arange(len(x))
)

assert np.array_equal(
    metadata["window_id"],
    combined["window_id"]
)

assert np.isfinite(x).all()

# Bearing characteristic frequency factors
factors = {
    "bpfi": 5.415,
    "bpfo": 3.585,
    "bsf": 2.357,
    "ftf": 0.3983
}

# Isolate the resonance frequency band
sos = butter(
    4,
    [2000, 5000],
    btype="bandpass",
    fs=FS,
    output="sos"
)

filtered = sosfiltfilt(
    sos, x, axis=1
)

# Hilbert transform and envelope
analytic_signal = hilbert(
    filtered, axis=1
)

envelope = np.abs(analytic_signal)

# Remove envelope DC component
centered = envelope - envelope.mean(
    axis=1, keepdims=True
)

hann = np.hanning(N)

spectra = np.abs(
    np.fft.rfft(
        centered * hann,
        axis=1
    )
) / hann.sum()

spectra[:, 1:-1] *= 2

frequency = np.fft.rfftfreq(
    N, d=1 / FS
)

resolution = FS / N

# Envelope frequency range of interest
analysis_mask = (
    (frequency > 0)
    & (frequency <= 1000)
)

rows = []

for i in range(len(x)):

    rpm = float(metadata.loc[i, "rpm"])

    if not np.isfinite(rpm) or rpm <= 0:
        raise ValueError("Invalid RPM")

    shaft_frequency = rpm / 60.0

    amplitude = spectra[i]

    power = amplitude ** 2

    total_power = power[
        analysis_mask
    ].sum()

    signal = centered[i]

    variance = np.mean(signal ** 2)

    env_kurtosis = (
        np.mean(signal ** 4)
        / variance ** 2
        if variance > EPS else 0.0
    )

    indices = np.flatnonzero(
        analysis_mask
    )

    peak_index = indices[
        np.argmax(amplitude[indices])
    ]

    features = {
        "window_id": i,

        "envelope_rms":
            np.sqrt(np.mean(envelope[i] ** 2)),

        "envelope_kurtosis":
            env_kurtosis,

        "envelope_dominant_frequency":
            frequency[peak_index]
            if total_power > EPS else 0.0,

        "envelope_spectral_power":
            total_power
    }

    # Calculate fault-specific features
    for name, factor in factors.items():

        target = shaft_frequency * factor

        # Allow for FFT resolution and speed variation
        tolerance = max(
            2 * resolution,
            0.02 * target
        )

        fundamental_mask = (
            np.abs(frequency - target)
            <= tolerance
        ) & analysis_mask

        fundamental_power = power[
            fundamental_mask
        ].sum()

        # First four harmonics
        harmonic_mask = np.zeros(
            len(frequency),
            dtype=bool
        )

        for harmonic in range(1, 5):

            harmonic_frequency = (
                harmonic * target
            )

            tolerance_h = max(
                2 * resolution,
                0.02 * harmonic_frequency
            )

            harmonic_mask |= (
                np.abs(
                    frequency - harmonic_frequency
                ) <= tolerance_h
            )

        harmonic_mask &= analysis_mask

        harmonic_power = power[
            harmonic_mask
        ].sum()

        features[
            f"env_{name}_fundamental_ratio"
        ] = fundamental_power / max(
            total_power, EPS
        )

        features[
            f"env_{name}_harmonic_ratio"
        ] = harmonic_power / max(
            total_power, EPS
        )

    rows.append(features)


# Create envelope feature dataset
envelope_features = pd.DataFrame(rows)

assert len(envelope_features.columns) - 1 == 12

assert np.isfinite(
    envelope_features.to_numpy()
).all()

envelope_features.to_csv(
    "envelope_features.csv",
    index=False
)

# Combine all 33 features
final = combined.merge(
    envelope_features,
    on="window_id",
    validate="one_to_one"
)

metadata_columns = [
    "window_id",
    "recording_id",
    "label",
    "condition",
    "motor_load_hp",
    "rpm"
]

feature_columns = [
    c for c in final.columns
    if c not in metadata_columns
]

assert len(feature_columns) == 33
assert len(final) == len(metadata)

final.to_csv(
    "final_features.csv",
    index=False
)

print("=" * 65)
print("BEARING ENVELOPE FEATURE EXTRACTION")
print("=" * 65)

print("Windows:", len(final))
print("Time-domain features: 7")
print("FFT spectral features: 14")
print("Envelope features: 12")
print("Total ML input features:", len(feature_columns))

print("All envelope features finite: PASS")

print("\nFIRST WINDOW ENVELOPE FEATURES")
print(envelope_features.iloc[0].to_string())

print("\nCLASS DISTRIBUTION")
print(final["condition"].value_counts())

# Plot envelope spectrum for each condition
fig, axes = plt.subplots(
    4, 1, figsize=(14, 12)
)

colors = {
    "bpfi": "red",
    "bpfo": "green",
    "bsf": "purple",
    "ftf": "orange"
}

for ax, label in zip(axes, range(4)):

    index = metadata.index[
        metadata["label"] == label
    ][0]

    rpm = metadata.loc[index, "rpm"]

    ax.plot(
        frequency,
        spectra[index],
        linewidth=1
    )

    for name, factor in factors.items():

        target = rpm / 60.0 * factor

        ax.axvline(
            target,
            color=colors[name],
            linestyle="--",
            alpha=0.8,
            label=f"{name.upper()} {target:.1f} Hz"
        )

    ax.set_title(
        metadata.loc[index, "condition"]
    )

    ax.set_xlim(0, 700)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Envelope amplitude")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

plt.tight_layout()

plt.savefig(
    "envelope_fault_comparison.png",
    dpi=160
)

plt.close()

print("\nSaved envelope_features.csv")
print("Saved final_features.csv")
print("Saved envelope_fault_comparison.png")

print("\nENVELOPE FEATURE EXTRACTION COMPLETE")
