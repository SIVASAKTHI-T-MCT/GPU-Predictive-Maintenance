
from pathlib import Path
from collections import Counter
import csv

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly


DATA_DIR = Path("data")
OUTPUT_DIR = DATA_DIR / "processed"

TARGET_FS = 12000
WINDOW_SIZE = 4096

# Provisional healthy baseline sampling rate.
NORMAL_FS = 48000

# Documented nominal motor speeds.
NOMINAL_RPM = [1797, 1772, 1750, 1730]

# Class identifiers.
CLASS_NAMES = {
    0: "Healthy",
    1: "Inner Race Fault",
    2: "Ball Fault",
    3: "Outer Race Fault"
}

# Starting file ID for each bearing condition.
GROUPS = {
    0: 97,
    1: 105,
    2: 118,
    3: 130
}


def load_recording(file_id, load_hp):

    path = DATA_DIR / f"{file_id}.mat"

    data = loadmat(path)

    signal_key = f"X{file_id:03d}_DE_time"
    rpm_key = f"X{file_id:03d}RPM"

    signal = data[signal_key].flatten()

    if not np.isfinite(signal).all():
        raise ValueError(f"Invalid samples in {path}")

    if rpm_key in data:
        rpm = int(data[rpm_key].item())
        rpm_source = "measured"
    else:
        rpm = NOMINAL_RPM[load_hp]
        rpm_source = "nominal"

    return signal, rpm, rpm_source


def resample_signal(signal, original_fs):

    if original_fs == 48000:
        signal = resample_poly(signal, 1, 4)

    elif original_fs != TARGET_FS:
        raise ValueError("Unsupported sampling rate")

    return signal.astype("<f4")


def create_windows(signal):

    num_windows = len(signal) // WINDOW_SIZE

    usable_samples = num_windows * WINDOW_SIZE

    trimmed_signal = signal[:usable_samples]

    windows = trimmed_signal.reshape(
        num_windows,
        WINDOW_SIZE
    )

    return windows


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    all_windows = []
    metadata = []

    window_id = 0

    for label, first_id in GROUPS.items():

        for load_hp in range(4):

            file_id = first_id + load_hp

            original_fs = (
                NORMAL_FS if label == 0 else TARGET_FS
            )

            signal, rpm, rpm_source = load_recording(
                file_id,
                load_hp
            )

            original_count = len(signal)

            processed = resample_signal(
                signal,
                original_fs
            )

            windows = create_windows(processed)

            all_windows.append(windows)

            for index in range(len(windows)):

                metadata.append({
                    "window_id": window_id,
                    "recording_id": file_id,
                    "label": label,
                    "condition": CLASS_NAMES[label],
                    "motor_load_hp": load_hp,
                    "rpm": rpm,
                    "rpm_source": rpm_source,
                    "original_fs": original_fs,
                    "fs_status": (
                        "assumed" if label == 0
                        else "documented"
                    ),
                    "sampling_rate": TARGET_FS,
                    "window_size": WINDOW_SIZE,
                    "start_sample": index * WINDOW_SIZE
                })

                window_id += 1

            print("=" * 45)
            print("File:", file_id)
            print("Condition:", CLASS_NAMES[label])
            print("Original samples:", original_count)
            print("Processed samples:", len(processed))
            print("Windows:", len(windows))
            print("RPM:", rpm)

    X = np.ascontiguousarray(
        np.concatenate(all_windows, axis=0),
        dtype="<f4"
    )

    binary_path = OUTPUT_DIR / "vibration_windows.bin"

    X.tofile(binary_path)

    metadata_path = OUTPUT_DIR / "metadata.csv"

    with open(metadata_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(metadata[0].keys())
        )

        writer.writeheader()
        writer.writerows(metadata)

    # Verify that the binary file can be reconstructed.
    recovered = np.fromfile(
        binary_path,
        dtype="<f4"
    ).reshape(-1, WINDOW_SIZE)

    assert np.array_equal(X, recovered)
    assert len(metadata) == X.shape[0]

    print("\n" + "=" * 45)
    print("PREPROCESSING COMPLETE")
    print("=" * 45)

    print("Dataset shape:", X.shape)
    print("Data type:", X.dtype)
    print("Total windows:", X.shape[0])
    print("Total samples:", X.size)
    print("Binary size:", binary_path.stat().st_size, "bytes")

    counts = Counter(
        row["label"] for row in metadata
    )

    print("\nClass distribution:")

    for label, name in CLASS_NAMES.items():
        print(name, ":", counts[label])

    print("\nBinary validation: PASSED")
    print("Binary file:", binary_path)
    print("Metadata file:", metadata_path)


if __name__ == "__main__":
    main()
