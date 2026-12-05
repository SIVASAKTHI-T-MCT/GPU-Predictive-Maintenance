
import ctypes
import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parent

FLOAT_PTR = ctypes.POINTER(ctypes.c_float)

N = 4096
BINS = N // 2 + 1


class CUDAFeatureExtractor:

    def __init__(self, windows):

        self.windows = int(windows)
        self.closed = True

        if self.windows <= 0:
            raise ValueError("Invalid batch size")

        self.lib = ctypes.CDLL(
            str(ROOT / "libcuda_features.so")
        )

        self.lib.cuda_features_init.argtypes = [
            ctypes.c_int
        ]

        self.lib.cuda_features_init.restype = (
            ctypes.c_int
        )

        self.lib.cuda_features_run.argtypes = [
            FLOAT_PTR,
            FLOAT_PTR,
            FLOAT_PTR,
            ctypes.c_int
        ]

        self.lib.cuda_features_run.restype = (
            ctypes.c_int
        )

        self.lib.cuda_features_close.argtypes = []
        self.lib.cuda_features_close.restype = (
            ctypes.c_int
        )

        status = self.lib.cuda_features_init(
            self.windows
        )

        if status != 0:
            self.lib.cuda_features_close()
            self.check(status)

        self.closed = False


    @staticmethod
    def check(status):

        if status != 0:
            raise RuntimeError(
                f"GPU feature extraction error: {status}"
            )


    def extract(self, signals):

        if self.closed:
            raise RuntimeError("Backend is closed")

        x = np.ascontiguousarray(
            signals,
            dtype=np.float32
        )

        if x.shape != (self.windows, N):
            raise ValueError(
                "Signal dimensions mismatch"
            )

        if not np.isfinite(x).all():
            raise ValueError("Invalid signal")

        stats = np.empty(
            (self.windows, 7),
            dtype=np.float32
        )

        amplitudes = np.empty(
            (self.windows, BINS),
            dtype=np.float32
        )

        status = self.lib.cuda_features_run(
            x.ctypes.data_as(FLOAT_PTR),
            stats.ctypes.data_as(FLOAT_PTR),
            amplitudes.ctypes.data_as(FLOAT_PTR),
            self.windows
        )

        self.check(status)

        if not np.isfinite(stats).all():
            raise RuntimeError("Invalid statistics")

        if not np.isfinite(amplitudes).all():
            raise RuntimeError("Invalid FFT amplitudes")

        return stats, amplitudes


    def close(self):

        if not self.closed:

            status = self.lib.cuda_features_close()

            self.closed = True

            self.check(status)


    def __enter__(self):
        return self


    def __exit__(self, exc_type, exc, tb):
        self.close()
