
import numpy as np

from scipy.signal import butter, sosfiltfilt, hilbert

N = 4096
FS = 12000
EPS = 1e-20

FREQ = np.fft.rfftfreq(N, d=1 / FS)
HANN = np.hanning(N)

BANDS = [
    (0, 500),
    (500, 1000),
    (1000, 2000),
    (2000, 3000),
    (3000, 4000),
    (4000, 6000)
]

FACTORS = {
    "bpfi": 5.415,
    "bpfo": 3.585,
    "bsf": 2.357,
    "ftf": 0.3983
}

SOS = butter(
    4,
    [2000, 5000],
    btype="bandpass",
    fs=FS,
    output="sos"
)


def normalize_signals(x):

    rms = np.sqrt(
        np.mean(x ** 2, axis=1, keepdims=True)
    )

    return x / np.maximum(rms, EPS)


def extract_features(x, rpm, normalize=False):

    x = np.asarray(x, dtype=np.float64)
    rpm = np.asarray(rpm, dtype=np.float64)

    assert x.ndim == 2
    assert x.shape[1] == N
    assert len(x) == len(rpm)
    assert np.isfinite(x).all()
    assert np.isfinite(rpm).all()
    assert (rpm > 0).all()

    if normalize:
        x = normalize_signals(x)

    # =====================================
    # 1. TIME-DOMAIN FEATURES
    # =====================================

    mean = x.mean(axis=1)

    centered = x - mean[:, None]

    energy = np.sum(x ** 2, axis=1)

    rms = np.sqrt(energy / N)

    variance = np.mean(
        centered ** 2, axis=1
    )

    stddev = np.sqrt(variance)

    peak = np.max(
        np.abs(x), axis=1
    )

    crest = np.divide(
        peak, rms,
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

    features = [
        mean,
        rms,
        stddev,
        peak,
        crest,
        kurtosis,
        energy
    ]

    # =====================================
    # 2. FFT SPECTRAL FEATURES
    # =====================================

    amp = np.abs(
        np.fft.rfft(
            centered * HANN,
            axis=1
        )
    ) / HANN.sum()

    amp[:, 1:-1] *= 2
    amp[:, 0] = 0

    power = amp ** 2
    power[:, 1:-1] *= 0.5

    total = power.sum(axis=1)

    probability = power / np.maximum(
        total[:, None], EPS
    )

    peak_index = np.argmax(
        amp[:, 1:], axis=1
    ) + 1

    dominant_freq = np.where(
        total > EPS,
        FREQ[peak_index],
        0.0
    )

    dominant_amp = amp[
        np.arange(len(x)), peak_index
    ]

    centroid = np.sum(
        probability * FREQ,
        axis=1
    )

    spread = np.sqrt(
        np.sum(
            probability
            * (FREQ - centroid[:, None]) ** 2,
            axis=1
        )
    )

    entropy = -np.sum(
        probability * np.log2(
            np.maximum(probability, EPS)
        ),
        axis=1
    ) / np.log2(len(FREQ) - 1)

    rms_freq = np.sqrt(
        np.sum(
            probability * FREQ ** 2,
            axis=1
        )
    )

    flatness = np.exp(
        np.mean(
            np.log(power[:, 1:] + EPS),
            axis=1
        )
    ) / (
        power[:, 1:].mean(axis=1) + EPS
    )

    flatness = np.where(
        total > EPS, flatness, 0.0
    )

    features.extend([
        dominant_freq,
        dominant_amp,
        centroid,
        spread,
        entropy,
        rms_freq,
        flatness,
        total
    ])

    # Frequency band ratios
    for low, high in BANDS:

        if high == FS / 2:

            mask = (
                (FREQ >= low)
                & (FREQ <= high)
            )

        else:

            mask = (
                (FREQ >= low)
                & (FREQ < high)
            )

        ratio = power[:, mask].sum(
            axis=1
        ) / np.maximum(total, EPS)

        features.append(ratio)

    # =====================================
    # 3. ENVELOPE FEATURES
    # =====================================

    filtered = sosfiltfilt(
        SOS, x, axis=1
    )

    envelope = np.abs(
        hilbert(filtered, axis=1)
    )

    env_centered = envelope - envelope.mean(
        axis=1, keepdims=True
    )

    env_rms = np.sqrt(
        np.mean(envelope ** 2, axis=1)
    )

    env_var = np.mean(
        env_centered ** 2,
        axis=1
    )

    env_fourth = np.mean(
        env_centered ** 4,
        axis=1
    )

    env_kurtosis = np.divide(
        env_fourth,
        env_var ** 2,
        out=np.zeros_like(env_fourth),
        where=env_var > EPS
    )

    env_amp = np.abs(
        np.fft.rfft(
            env_centered * HANN,
            axis=1
        )
    ) / HANN.sum()

    env_amp[:, 1:-1] *= 2

    env_power = env_amp ** 2

    analysis_mask = (
        (FREQ > 0) & (FREQ <= 1000)
    )

    env_total = env_power[
        :, analysis_mask
    ].sum(axis=1)

    indices = np.flatnonzero(
        analysis_mask
    )

    env_peak = indices[
        np.argmax(
            env_amp[:, analysis_mask],
            axis=1
        )
    ]

    env_dominant = np.where(
        env_total > EPS,
        FREQ[env_peak],
        0.0
    )

    features.extend([
        env_rms,
        env_kurtosis,
        env_dominant,
        env_total
    ])

    # Bearing characteristic frequencies
    shaft = rpm / 60.0

    for factor in FACTORS.values():

        target = shaft * factor

        tolerance = np.maximum(
            2 * FS / N,
            0.02 * target
        )

        fundamental_mask = (
            np.abs(
                FREQ[None, :] - target[:, None]
            ) <= tolerance[:, None]
        ) & analysis_mask[None, :]

        fundamental_ratio = np.sum(
            env_power * fundamental_mask,
            axis=1
        ) / np.maximum(env_total, EPS)

        harmonic_mask = np.zeros(
            env_power.shape,
            dtype=bool
        )

        for harmonic in range(1, 5):

            target_h = target * harmonic

            tolerance_h = np.maximum(
                2 * FS / N,
                0.02 * target_h
            )

            harmonic_mask |= (
                np.abs(
                    FREQ[None, :]
                    - target_h[:, None]
                ) <= tolerance_h[:, None]
            )

        harmonic_mask &= analysis_mask[None, :]

        harmonic_ratio = np.sum(
            env_power * harmonic_mask,
            axis=1
        ) / np.maximum(env_total, EPS)

        features.extend([
            fundamental_ratio,
            harmonic_ratio
        ])

    result = np.column_stack(features)

    assert result.shape == (len(x), 33)
    assert np.isfinite(result).all()

    return result


def add_noise(x, snr_db, rng):

    centered = x - x.mean(
        axis=1, keepdims=True
    )

    signal_power = np.mean(
        centered ** 2,
        axis=1,
        keepdims=True
    )

    noise = rng.normal(
        size=x.shape
    )

    noise -= noise.mean(
        axis=1, keepdims=True
    )

    noise_power = np.mean(
        noise ** 2,
        axis=1,
        keepdims=True
    )

    target_power = (
        signal_power /
        (10 ** (snr_db / 10))
    )

    noise *= np.sqrt(
        target_power /
        np.maximum(noise_power, EPS)
    )

    return x + noise
