"""A common interface over the inference runtimes that are benchmarked.

``prepare`` turns a raw ``(batch, 30)`` int16 array into the runtime input
(tensor, ONNX feed or CatBoost feature matrix); ``predict`` runs the model.
The benchmark times ``predict`` alone (model-only) and ``read + prepare +
predict`` (end-to-end) inside the same repetition.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np


class Predictor(Protocol):
    runtime: str

    def prepare(self, packets: np.ndarray) -> Any: ...
    def predict(self, prepared: Any) -> Any: ...
    def synchronize(self) -> None: ...


class TorchPredictor:
    runtime = "torch"

    def __init__(self, model: Any, device: str = "cpu") -> None:
        import torch

        self._torch = torch
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()

    def prepare(self, packets: np.ndarray) -> Any:
        return self._torch.as_tensor(packets).to(self.device)

    def predict(self, prepared: Any) -> Any:
        with self._torch.inference_mode():
            return self.model(prepared)

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            self._torch.cuda.synchronize(self.device)


class OnnxRuntimePredictor:
    runtime = "onnxruntime"

    def __init__(self, onnx_path: Path, threads: int = 1) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def prepare(self, packets: np.ndarray) -> dict[str, np.ndarray]:
        return {self.input_name: np.ascontiguousarray(packets, dtype=np.int16)}

    def predict(self, prepared: dict[str, np.ndarray]) -> np.ndarray:
        return self.session.run(None, prepared)[0]

    def synchronize(self) -> None:
        pass


class CatBoostPredictor:
    """Feature extraction (33 aggregates + 30 raw sizes) followed by CatBoost."""

    runtime = "catboost"

    def __init__(self, model_path: Path, threads: int = 1) -> None:
        from catboost import CatBoostClassifier

        from ..features import extract_features

        self._extract = extract_features
        self.model = CatBoostClassifier()
        self.model.load_model(str(model_path))
        self.threads = threads

    def prepare(self, packets: np.ndarray) -> np.ndarray:
        return self._extract(packets)

    def predict(self, prepared: np.ndarray) -> np.ndarray:
        return self.model.predict(prepared, prediction_type="RawFormulaVal", thread_count=self.threads)

    def synchronize(self) -> None:
        pass
