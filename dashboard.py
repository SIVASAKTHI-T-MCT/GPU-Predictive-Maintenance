
import time
import threading

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from scipy.signal import sosfiltfilt, hilbert

from gpu_diagnostic_pipeline import GPUDiagnosticSystem

from feature_pipeline import (
    add_noise,
    normalize_signals,
    SOS,
    FACTORS,
    HANN,
    FREQ
)

ROOT = Path(__file__).resolve().parent

N = 4096
FS = 12000

CLASSES = {
    0: "Healthy",
    1: "Inner Race Fault",
    2: "Ball Fault",
    3: "Outer Race Fault"
}

COLORS = {
    0: "#10B981",
    1: "#F59E0B",
    2: "#F97316",
    3: "#EF4444"
}

st.set_page_config(
    page_title="GPU Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

plt.style.use("dark_background")


# =========================================
# LOAD DATASET AND BENCHMARK RESULTS
# =========================================

@st.cache_data
def load_dataset():

    signals = np.fromfile(
        ROOT / "data/processed/vibration_windows.bin",
        dtype="<f4"
    ).reshape(-1, N)

    metadata = pd.read_csv(
        ROOT / "data/processed/metadata.csv"
    )

    assert len(signals) == len(metadata)

    assert np.array_equal(
        metadata["window_id"].to_numpy(),
        np.arange(len(signals))
    )

    return signals, metadata


@st.cache_data
def load_benchmark():

    return pd.read_csv(
        ROOT / "final_pipeline_benchmark.csv"
    )


# =========================================
# PERSISTENT GPU SYSTEM
# =========================================

@st.cache_resource
def initialize_gpu():

    start = time.perf_counter()

    system = GPUDiagnosticSystem(
        batch_size=1
    )

    initialization_ms = (
        time.perf_counter() - start
    ) * 1000

    # Serialize access to the native libraries.
    lock = threading.Lock()

    return system, lock, initialization_ms


try:

    signals, metadata = load_dataset()

    benchmark = load_benchmark()

except Exception as error:

    st.error(f"Dataset loading failed: {error}")

    st.stop()


# =========================================
# SESSION STATE
# =========================================

if "diagnostic_history" not in st.session_state:

    st.session_state.diagnostic_history = []

if "latest_result" not in st.session_state:

    st.session_state.latest_result = None


# =========================================
# DASHBOARD HEADER
# =========================================

st.title("⚙️ GPU Predictive Maintenance")

st.subheader(
    "Industrial Bearing Health Monitoring System"
)

st.caption(
    "CUDA C++ | cuFFT | Physics-informed "
    "signal processing | Robust machine learning"
)

st.info(
    "Dataset replay demonstration — "
    "not connected to a physical vibration sensor."
)


# =========================================
# SIDEBAR CONTROLS
# =========================================

st.sidebar.header("Machine Configuration")

condition = st.sidebar.selectbox(
    "Actual bearing condition",
    list(CLASSES.values())
)

label = next(
    key for key, value in CLASSES.items()
    if value == condition
)

available = metadata[
    metadata["label"] == label
]

recording = st.sidebar.selectbox(
    "Recording ID",
    available["recording_id"].unique().tolist()
)

recording_data = available[
    available["recording_id"] == recording
]

window_id = st.sidebar.selectbox(
    "Vibration window",
    recording_data["window_id"].tolist()
)

st.sidebar.divider()

st.sidebar.header("Signal Disturbance")

with st.sidebar.form("diagnostic_controls"):

    gain = st.slider(
        "Sensor gain",
        min_value=0.25,
        max_value=3.0,
        value=1.0,
        step=0.25
    )

    noise_enabled = st.checkbox(
        "Inject Gaussian noise"
    )

    snr = st.slider(
        "Signal-to-noise ratio (dB)",
        min_value=0,
        max_value=40,
        value=20
    )

    noise_seed = st.number_input(
        "Noise seed",
        min_value=0,
        max_value=100000,
        value=42
    )

    run = st.form_submit_button(
        "Run CUDA Diagnosis",
        type="primary",
        use_container_width=True
    )

st.sidebar.divider()

st.sidebar.markdown(
    "**GPU:** NVIDIA GeForce RTX 3050"
)

st.sidebar.markdown(
    "**Sampling rate:** 12,000 Hz"
)

st.sidebar.markdown(
    "**Window size:** 4096 samples"
)

st.sidebar.markdown(
    "**Model:** Logistic Regression"
)

st.sidebar.markdown(
    "**Features:** 33"
)


# =========================================
# EXECUTE REAL CUDA DIAGNOSIS
# =========================================

if run or st.session_state.latest_result is None:

    try:

        with st.spinner(
            "Running CUDA diagnostic pipeline..."
        ):

            system, lock, init_ms = initialize_gpu()

            original = signals[
                int(window_id)
            ].astype(np.float64)

            meta = metadata.iloc[int(window_id)]

            disturbed = original.copy() * gain

            if noise_enabled:

                disturbed = add_noise(
                    disturbed.reshape(1, N),
                    snr,
                    np.random.default_rng(
                        int(noise_seed)
                    )
                )[0]

            rpm = float(meta["rpm"])

            with lock:

                output, features, timings = (
                    system.diagnose(
                        disturbed.reshape(1, N),
                        np.array([rpm])
                    )
                )

            prediction = output.iloc[0].to_dict()

            prediction["window_id"] = int(window_id)

            prediction["recording_id"] = int(recording)

            prediction["actual_label"] = int(meta["label"])

            prediction["actual_condition"] = CLASSES[
                int(meta["label"])
            ]

            prediction["motor_load_hp"] = int(
                meta["motor_load_hp"]
            )

            prediction["sensor_gain"] = float(gain)

            prediction["snr_db"] = (
                snr if noise_enabled else "Clean"
            )

            prediction["correct"] = (
                prediction["predicted_label"]
                == prediction["actual_label"]
            )

            prediction.update(timings)

            st.session_state.latest_result = {
                "prediction": prediction,
                "original": original,
                "signal": disturbed,
                "features": features[0],
                "initialization_ms": init_ms
            }

            st.session_state.diagnostic_history.append(
                prediction.copy()
            )

    except Exception as error:

        st.exception(error)

        st.stop()


# Always display the last executed configuration,
# not unsent sidebar changes.

result = st.session_state.latest_result

p = result["prediction"]

x = result["signal"]

original = result["original"]

rpm = float(p["rpm"])

predicted = p["predicted_condition"]

probability = float(p["model_probability"])

st.caption(
    f"Last executed: recording "
    f"{p['recording_id']} | "
    f"window {p['window_id']} | "
    f"gain {p['sensor_gain']}x | "
    f"SNR {p['snr_db']}"
)


# =========================================
# MACHINE STATUS
# =========================================

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Predicted Condition",
    predicted
)

c2.metric(
    "Model Probability",
    f"{probability * 100:.3f}%"
)

c3.metric(
    "Shaft Speed",
    f"{rpm:.0f} RPM"
)

c4.metric(
    "Diagnostic Latency",
    f"{p['total_ms']:.3f} ms"
)

if int(p["predicted_label"]) == 0:

    st.success(
        "Model diagnosis: Healthy bearing"
    )

else:

    st.warning(
        f"Model diagnosis: {predicted}"
    )

if p["correct"]:

    st.success(
        "Prediction matches recorded fault label."
    )

else:

    st.error(
        "Prediction differs from recorded fault label. "
        f"Actual condition: {p['actual_condition']}"
    )

c5, c6, c7, c8 = st.columns(4)

c5.metric(
    "Raw Vibration RMS",
    f"{p['raw_rms']:.6f}"
)

c6.metric(
    "Raw Vibration Peak",
    f"{p['raw_peak']:.6f}"
)

c7.metric(
    "Motor Load",
    f"{p['motor_load_hp']} HP"
)

c8.metric(
    "Window Duration",
    f"{N / FS * 1000:.2f} ms"
)


# =========================================
# PROBABILITY GRAPH
# =========================================

st.divider()

st.subheader("Bearing Fault Probabilities")

probabilities = [
    float(p["p_healthy"]),
    float(p["p_inner"]),
    float(p["p_ball"]),
    float(p["p_outer"])
]

fig, ax = plt.subplots(
    figsize=(10, 3)
)

bars = ax.barh(
    list(CLASSES.values()),
    np.array(probabilities) * 100,
    color=list(COLORS.values())
)

ax.set_xlim(0, 115)

ax.set_xlabel("Model probability (%)")

ax.invert_yaxis()

ax.bar_label(
    bars,
    fmt="%.3f%%",
    padding=4
)

ax.grid(axis="x", alpha=0.15)

fig.tight_layout()

st.pyplot(fig)

plt.close(fig)


# =========================================
# SIGNAL ANALYSIS
# =========================================

st.divider()

wave_tab, fft_tab, envelope_tab = st.tabs([
    "Vibration Waveform",
    "Frequency Spectrum",
    "Envelope Analysis"
])

t = np.arange(N) / FS

with wave_tab:

    fig, ax = plt.subplots(
        figsize=(13, 4)
    )

    ax.plot(
        t * 1000,
        original,
        color="#64748B",
        linewidth=0.8,
        label="Original"
    )

    ax.plot(
        t * 1000,
        x,
        color="#38BDF8",
        linewidth=0.8,
        alpha=0.85,
        label="Diagnostic input"
    )

    ax.set_xlabel("Time (ms)")

    ax.set_ylabel("Vibration amplitude")

    ax.legend()

    ax.grid(alpha=0.15)

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# Recompute spectra for visualization using
# the same reference signal processing method.

normalized = normalize_signals(
    x.reshape(1, N)
)[0]

centered = normalized - normalized.mean()

amplitude = np.abs(
    np.fft.rfft(centered * HANN)
) / HANN.sum()

amplitude[1:-1] *= 2

amplitude[0] = 0

with fft_tab:

    fig, ax = plt.subplots(
        figsize=(13, 4)
    )

    ax.plot(
        FREQ,
        amplitude,
        color="#38BDF8",
        linewidth=1
    )

    ax.set_xlim(0, FS / 2)

    ax.set_xlabel("Frequency (Hz)")

    ax.set_ylabel("Normalized amplitude")

    ax.grid(alpha=0.15)

    ax.axvspan(
        2000,
        5000,
        color="#F59E0B",
        alpha=0.08,
        label="Envelope filter band"
    )

    ax.legend()

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


with envelope_tab:

    filtered = sosfiltfilt(
        SOS, normalized
    )

    envelope = np.abs(
        hilbert(filtered)
    )

    env_centered = envelope - envelope.mean()

    env_spectrum = np.abs(
        np.fft.rfft(
            env_centered * HANN
        )
    ) / HANN.sum()

    env_spectrum[1:-1] *= 2

    fig, ax = plt.subplots(
        figsize=(13, 4)
    )

    ax.plot(
        FREQ,
        env_spectrum,
        color="#38BDF8",
        linewidth=1.1
    )

    shaft_frequency = rpm / 60.0

    marker_colors = {
        "bpfi": "#EF4444",
        "bpfo": "#10B981",
        "bsf": "#A855F7",
        "ftf": "#F59E0B"
    }

    for name, factor in FACTORS.items():

        frequency = factor * shaft_frequency

        ax.axvline(
            frequency,
            linestyle="--",
            color=marker_colors[name],
            label=f"{name.upper()}: {frequency:.2f} Hz"
        )

    ax.set_xlim(0, 700)

    ax.set_xlabel("Envelope frequency (Hz)")

    ax.set_ylabel("Normalized amplitude")

    ax.legend()

    ax.grid(alpha=0.15)

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "Markers represent theoretical bearing "
        "characteristic frequencies."
    )


# =========================================
# CPU VS GPU PERFORMANCE
# =========================================

st.divider()

st.subheader("CUDA Performance Analysis")

last = benchmark.iloc[-1]

b1, b2, b3, b4 = st.columns(4)

b1.metric(
    "CPU Batch Latency",
    f"{last['cpu_pipeline_ms']:.3f} ms"
)

b2.metric(
    "GPU Batch Latency",
    f"{last['gpu_pipeline_ms']:.3f} ms"
)

b3.metric(
    "Full Pipeline Speedup",
    f"{last['speedup_vs_cpu']:.3f}x"
)

b4.metric(
    "CUDA Inference Model",
    "544 bytes"
)

st.caption(
    "Recorded benchmark results for 450 windows. "
    "These values are separate from the current "
    "interactive diagnostic latency."
)

fig, ax = plt.subplots(
    figsize=(12, 5)
)

positions = np.arange(len(benchmark))

width = 0.25

ax.bar(
    positions - width,
    benchmark["cpu_pipeline_ms"],
    width,
    label="CPU only",
    color="#64748B"
)

ax.bar(
    positions,
    benchmark["hybrid_pipeline_ms"],
    width,
    label="CPU features + CUDA inference",
    color="#F59E0B"
)

ax.bar(
    positions + width,
    benchmark["gpu_pipeline_ms"],
    width,
    label="GPU-assisted pipeline",
    color="#10B981"
)

ax.set_xticks(
    positions,
    benchmark["batch_size"].astype(str)
)

ax.set_xlabel("Batch size")

ax.set_ylabel("Median processing time (ms)")

ax.legend()

ax.grid(axis="y", alpha=0.15)

fig.tight_layout()

st.pyplot(fig)

plt.close(fig)

with st.expander("Current diagnostic timing details"):

    st.write({
        "Feature extraction (ms)":
            p["feature_extraction_ms"],

        "CUDA inference (ms)":
            p["inference_ms"],

        "Total diagnosis (ms)":
            p["total_ms"],

        "One-time initialization (ms)":
            result["initialization_ms"]
    })


# =========================================
# FEATURE INSPECTION
# =========================================

with st.expander("Inspect all 33 diagnostic features"):

    import json

    with open(
        ROOT / "models/model_config.json"
    ) as file:

        config = json.load(file)

    feature_table = pd.DataFrame({
        "Feature": config["feature_names"],
        "Value": result["features"]
    })

    st.dataframe(
        feature_table,
        use_container_width=True,
        hide_index=True
    )


# =========================================
# DIAGNOSTIC HISTORY
# =========================================

st.divider()

st.subheader("Diagnostic History")

history = pd.DataFrame(
    st.session_state.diagnostic_history
)

columns = [
    "window_id",
    "recording_id",
    "actual_condition",
    "predicted_condition",
    "model_probability",
    "sensor_gain",
    "snr_db",
    "raw_rms",
    "total_ms",
    "correct"
]

st.dataframe(
    history.reindex(columns=columns),
    use_container_width=True,
    hide_index=True
)

st.download_button(
    "Download Diagnostic History",
    data=history.to_csv(index=False),
    file_name="bearing_diagnostic_history.csv",
    mime="text/csv"
)

if st.button("Clear Diagnostic History"):

    st.session_state.diagnostic_history = []

    st.rerun()


# =========================================
# LIMITATIONS
# =========================================

st.divider()

st.caption(
    "Experimental CWRU bearing fault classifier. "
    "The model was trained using the selected "
    "16 recordings and synthetic augmentation. "
    "Model probabilities are not calibrated "
    "industrial reliability estimates. "
    "Healthy source sampling rate is assumed. "
    "This application performs fault classification, "
    "not remaining useful life prediction."
)
