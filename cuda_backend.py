
import ctypes
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent

FLOAT_PTR = ctypes.POINTER(ctypes.c_float)
INT_PTR = ctypes.POINTER(ctypes.c_int32)


class CUDAClassifier:

    def __init__(self, max_windows=450):

        self.capacity = max_windows
        self.closed = True

        self.lib = ctypes.CDLL(
            str(ROOT / "libcuda_predict.so")
        )

        self.lib.cuda_predict_init.argtypes = [
            FLOAT_PTR,
            FLOAT_PTR,
            INT_PTR,
            ctypes.c_int
        ]

        self.lib.cuda_predict_init.restype = (
            ctypes.c_int
        )

        self.lib.cuda_predict_batch.argtypes = [
            FLOAT_PTR,
            FLOAT_PTR,
            INT_PTR,
            ctypes.c_int
        ]

        self.lib.cuda_predict_batch.restype = (
            ctypes.c_int
        )

        self.lib.cuda_predict_close.argtypes = []
        self.lib.cuda_predict_close.restype = (
            ctypes.c_int
        )

        self.lib.cuda_predict_error.argtypes = [
            ctypes.c_int
        ]

        self.lib.cuda_predict_error.restype = (
            ctypes.c_char_p
        )

        weights = np.fromfile(
            ROOT / "models/lr_weights.bin",
            dtype="<f4"
        )

        bias = np.fromfile(
            ROOT / "models/lr_bias.bin",
            dtype="<f4"
        )

        self.classes = np.fromfile(
            ROOT / "models/lr_classes.bin",
            dtype="<i4"
        )

        assert weights.size == 132
        assert bias.size == 4
        assert self.classes.size == 4

        assert np.isfinite(weights).all()
        assert np.isfinite(bias).all()

        status = self.lib.cuda_predict_init(
            weights.ctypes.data_as(FLOAT_PTR),
            bias.ctypes.data_as(FLOAT_PTR),
            self.classes.ctypes.data_as(INT_PTR),
            max_windows
        )

        self.check(status)

        self.closed = False


    def check(self, status):

        if status != 0:

            message = self.lib.cuda_predict_error(
                status
            ).decode()

            raise RuntimeError(
                f"CUDA error {status}: {message}"
            )


    def predict(self, features):

        if self.closed:
            raise RuntimeError("Classifier closed")

        x = np.ascontiguousarray(
            features,
            dtype=np.float32
        )

        if x.ndim != 2 or x.shape[1] != 33:
            raise ValueError("Expected N x 33 features")

        if not 0 < len(x) <= self.capacity:
            raise ValueError("Invalid batch size")

        if not np.isfinite(x).all():
            raise ValueError("Non-finite features")

        probabilities = np.empty(
            (len(x), 4),
            dtype=np.float32
        )

        predictions = np.empty(
            len(x),
            dtype=np.int32
        )

        status = self.lib.cuda_predict_batch(
            x.ctypes.data_as(FLOAT_PTR),
            probabilities.ctypes.data_as(FLOAT_PTR),
            predictions.ctypes.data_as(INT_PTR),
            len(x)
        )

        self.check(status)

        if not np.isfinite(probabilities).all():
            raise RuntimeError("Invalid probabilities")

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-6
        ):
            raise RuntimeError("Invalid probability sum")

        return predictions, probabilities


    def close(self):

        if not self.closed:

            status = self.lib.cuda_predict_close()

            self.closed = True

            self.check(status)


    def __enter__(self):
        return self


    def __exit__(self, exc_type, exc, tb):
        self.close()
