"""Frozen ImageNet Swin-Tiny embeddings from original RGB photographs."""

from __future__ import annotations

import time

import numpy as np
import torch
from PIL import Image
from torchvision.models import Swin_T_Weights, swin_t


class SwinBackbone:
    """One 768-value, unstandardised float32 vector per RGB uint8 image."""

    def __init__(self, device: str = "cpu") -> None:
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be 'cpu' or 'cuda'")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this PyTorch environment")
        self.device = torch.device(device)
        self.weights = Swin_T_Weights.IMAGENET1K_V1
        self.preprocess = self.weights.transforms()
        self.model = swin_t(weights=self.weights)  # Load the real checkpoint before replacing its head.
        self.original_parameter_count = sum(p.numel() for p in self.model.parameters())
        self.classifier_parameter_count = sum(p.numel() for p in self.model.head.parameters())
        self.model.head = torch.nn.Identity()
        self.model.eval()
        self.model.requires_grad_(False)
        self.backbone_parameter_count = sum(p.numel() for p in self.model.parameters())
        self.output_dim = 768

    @property
    def preparation_settings(self) -> dict:
        """Actual settings resolved by the installed torchvision weights preset."""
        t = self.preprocess
        return {
            "source": "Swin_T_Weights.IMAGENET1K_V1.transforms()",
            "input": "original RGB uint8 photograph",
            "resize_shorter_side": list(t.resize_size),
            "resize_interpolation": t.interpolation.value,
            "antialias": bool(t.antialias),
            "center_crop": list(t.crop_size),
            "pixel_range_before_normalisation": [0.0, 1.0],
            "mean": list(t.mean),
            "std": list(t.std),
            "output_shape": [3, 224, 224],
            "output_dtype": "float32",
        }

    def prepare_image(self, rgb: np.ndarray) -> torch.Tensor:
        """Prepare HxWx3 uint8 RGB once; return a CPU (3,224,224) float32 tensor."""
        if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("image must be a HxWx3 NumPy RGB array")
        if rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 1:
            raise ValueError("image must be nonempty RGB uint8")
        prepared = self.preprocess(Image.fromarray(rgb))
        if prepared.shape != (3, 224, 224) or prepared.dtype != torch.float32:
            raise RuntimeError("Unexpected torchvision preparation output")
        return prepared

    def forward_prepared(self, batch: torch.Tensor) -> torch.Tensor:
        """Run the frozen network on a prepared Bx3x224x224 tensor already on device."""
        if not isinstance(batch, torch.Tensor) or batch.ndim != 4 or batch.shape[1:] != (3, 224, 224):
            raise ValueError("prepared batch must have shape (B,3,224,224)")
        if batch.shape[0] < 1 or batch.dtype != torch.float32 or batch.device != self.device:
            raise ValueError("prepared batch must be nonempty float32 on the selected device")
        with torch.inference_mode():
            output = self.model(batch)
        if output.shape != (batch.shape[0], self.output_dim):
            raise RuntimeError(f"Expected (B,{self.output_dim}) features; got {tuple(output.shape)}")
        if not torch.isfinite(output).all().item():
            raise ValueError("Swin embedding contains nonfinite values")
        return output

    def _synchronise(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def extract_batch(self, images: list[np.ndarray]) -> tuple[np.ndarray, dict[str, float]]:
        """Return (B,768) float32 features and batch-level stage timings in seconds.

        Timings exclude image-file loading, model construction, weight download, and saving.
        Input-device transfer and CPU output conversion are timed separately from inference.
        """
        if not images:
            raise ValueError("images must be a nonempty list")
        start = time.perf_counter()
        prepared = torch.stack([self.prepare_image(image) for image in images])
        after_prepare = time.perf_counter()
        batch = prepared.to(self.device)
        self._synchronise()
        after_input_transfer = time.perf_counter()
        output = self.forward_prepared(batch)
        self._synchronise()
        after_inference = time.perf_counter()
        values = output.cpu().numpy().astype(np.float32, copy=False)
        self._synchronise()
        after_output_transfer = time.perf_counter()
        return values, {
            "preparation_seconds": after_prepare - start,
            "input_transfer_seconds": after_input_transfer - after_prepare,
            "inference_seconds": after_inference - after_input_transfer,
            "output_transfer_conversion_seconds": after_output_transfer - after_inference,
            "total_seconds": after_output_transfer - start,
        }

    def extract_image(self, image: np.ndarray) -> np.ndarray:
        """Convenience single-image extraction; returns a (768,) float32 copy."""
        return self.extract_batch([image])[0][0].copy()
