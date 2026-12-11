"""Export a trained network to ONNX and verify that ONNX Runtime reproduces it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .predictors import OnnxRuntimePredictor


def export_onnx(model: nn.Module, path: Path, opset: int = 17) -> Path:
    """Export with a dynamic batch axis and the raw int16 packet matrix as input.

    All preprocessing (masking, embeddings, flow features) is inside the graph,
    so a consumer needs only ONNX Runtime - no project code and no PyTorch.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    example = torch.zeros((2, 30), dtype=torch.int16)
    example[:, :3] = torch.tensor([120, -1448, 64], dtype=torch.int16)
    try:
        # TorchScript-based exporter: no extra dependencies, stable for this graph.
        torch.onnx.export(
            model,
            (example,),
            str(path),
            input_names=["packets"],
            output_names=["logits"],
            dynamic_axes={"packets": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=opset,
            dynamo=False,
        )
    except (TypeError, RuntimeError, NotImplementedError):
        # PyTorch versions without the legacy exporter: torch.export-based path.
        torch.onnx.export(
            model,
            (example,),
            str(path),
            input_names=["packets"],
            output_names=["logits"],
            dynamic_shapes={"packets": {0: torch.export.Dim("batch")}},
            dynamo=True,
        )
    return path


def compare_with_torch(
    model: nn.Module, onnx_path: Path, packets: np.ndarray, batch_size: int = 4096
) -> tuple[dict[str, float | int], np.ndarray]:
    """Largest logit difference and top-1 agreement between PyTorch and ONNX Runtime.

    Also returns the ONNX Runtime top-1 predictions, so callers can compute
    quality metrics of the exported model itself.
    """

    model = model.cpu().eval()
    session = OnnxRuntimePredictor(onnx_path, threads=max(1, torch.get_num_threads()))
    max_difference = 0.0
    disagreements = 0
    onnx_predictions: list[np.ndarray] = []
    for start in range(0, len(packets), batch_size):
        batch = np.ascontiguousarray(packets[start : start + batch_size], dtype=np.int16)
        with torch.inference_mode():
            reference = model(torch.as_tensor(batch)).numpy()
        candidate = session.predict(session.prepare(batch))
        max_difference = max(max_difference, float(np.abs(reference - candidate).max()))
        disagreements += int((reference.argmax(axis=1) != candidate.argmax(axis=1)).sum())
        onnx_predictions.append(candidate.argmax(axis=1))
    report = {
        "rows": int(len(packets)),
        "max_abs_logit_difference": max_difference,
        "top1_disagreements": disagreements,
        "top1_agreement": 1.0 - disagreements / max(len(packets), 1),
    }
    return report, np.concatenate(onnx_predictions)
