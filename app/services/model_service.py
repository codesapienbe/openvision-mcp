"""Model management service: load model once and provide inference API.

This implementation attempts to load a torchvision EfficientNet-B0 model when
`torch` and `torchvision` are available. If those packages are not
installed in the environment the service falls back to a stubbed predictor
that raises until a model is available.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
from typing import Any, List, Optional

from PIL import Image

from app.config import AppConfig

DEFAULT_IMAGENET_CLASSES_URL = (
    "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
)


class ModelService:
    """Model service that loads a torchvision model at startup and exposes
    a non-blocking `predict` API. If torch is unavailable the service will
    operate in a degraded stub mode but will log actionable messages.
    """

    def __init__(self, config: AppConfig, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.model: Optional[Any] = None
        self.device: Optional[Any] = None
        self.transforms = None
        self.model_name: Optional[str] = None
        self.class_labels: Optional[List[str]] = None
        self._has_torch: bool = False

    async def initialize(self) -> None:
        """Load model in a thread to avoid blocking the event loop."""
        self.logger.info(
            "model_service.initialize", extra={"component": "model_service"}
        )
        await asyncio.to_thread(self._load_model)
        # attempt to load ImageNet labels (local path or remote)
        await asyncio.to_thread(self._load_labels)
        if self.model is not None:
            self.logger.info(
                "model_service.ready",
                extra={"component": "model_service", "model": self.model_name},
            )
        else:
            self.logger.warning(
                "model_service.degraded", extra={"component": "model_service"}
            )

    def _load_model(self) -> None:
        """Synchronous model loading implementation using torchvision.

        Tries to import torch/torchvision and load a pre-trained EfficientNet-B0
        model to CPU. Supports optional TorchScript loading/conversion and
        dynamic quantization to reduce memory usage. If imports fail, leaves
        `self.model` as None which will trigger degraded behavior at inference
        time.
        """
        try:
            import torch
            import torchvision.models as models
            import torchvision.transforms as transforms

            self._has_torch = True
            self.device = torch.device("cpu")

            model = None

            # If a pre-saved TorchScript model is provided, try to load it first
            if getattr(self.config, "use_torchscript", False) and getattr(
                self.config, "torchscript_model_path", ""
            ):
                ts_path = self.config.torchscript_model_path
                try:
                    if os.path.isfile(ts_path):
                        model = torch.jit.load(ts_path, map_location=self.device)
                        model.eval()
                        self.model = model
                        self.model_name = os.path.basename(ts_path)
                        self.logger.info(
                            "loaded_torchscript_model",
                            extra={"component": "model_service", "source": ts_path},
                        )
                except Exception:
                    self.logger.exception("failed_to_load_torchscript_model")
                    model = None

            # If no TorchScript file was loaded, either load a persisted trained
            # model (if configured) or instantiate a torchvision pretrained
            # backbone based on configuration. This enables serving fine-tuned
            # models exported by the training script.
            if model is None:
                # prefer a persisted trained model path if provided
                trained_path = getattr(self.config, "trained_model_path", "")
                if trained_path and os.path.isfile(trained_path):
                    try:
                        model = torch.jit.load(trained_path, map_location=self.device)
                        model.eval()
                        self.model = model
                        self.model_name = os.path.basename(trained_path)
                        self.logger.info(
                            "loaded_trained_torchscript_model",
                            extra={"component": "model_service", "source": trained_path},
                        )
                    except Exception:
                        self.logger.exception("failed_to_load_trained_torchscript_model")
                        model = None

                if model is None:
                    # instantiate based on configured model_name
                    mn = getattr(self.config, "model_name", "efficientnet_b0")
                    if mn == "resnet50":
                        model = models.resnet50(pretrained=True)
                        self.model_name = "resnet50"
                    elif mn == "efficientnet_b4":
                        model = models.efficientnet_b4(pretrained=True)
                        self.model_name = "efficientnet_b4"
                    else:
                        model = models.efficientnet_b0(pretrained=True)
                        self.model_name = "efficientnet_b0"
                    model.eval()
                    self.model = model
                    self.logger.info(
                        "model_loaded",
                        extra={"component": "model_service", "model": self.model_name},
                    )

                # Apply dynamic quantization if requested (safe, targets Linear)
                if getattr(self.config, "use_dynamic_quantization", False):
                    try:
                        # Only quantize supported modules (Linear) to avoid
                        # unsupported transforms for vision backbones.
                        self.model = torch.quantization.quantize_dynamic(
                            self.model, {torch.nn.Linear}, dtype=torch.qint8
                        )
                        self.logger.info(
                            "applied_dynamic_quantization",
                            extra={
                                "component": "model_service",
                                "model": self.model_name,
                            },
                        )
                    except Exception:
                        self.logger.exception("failed_to_apply_dynamic_quantization")

                # Optionally convert the (possibly quantized) model to TorchScript
                if getattr(self.config, "use_torchscript", False):
                    try:
                        # Use tracing with a representative input where possible.
                        dummy = torch.randn(1, 3, 224, 224)
                        try:
                            scripted = torch.jit.trace(self.model, dummy)
                        except Exception:
                            scripted = torch.jit.script(self.model)
                        self.model = scripted
                        self.logger.info(
                            "converted_model_to_torchscript",
                            extra={
                                "component": "model_service",
                                "model": self.model_name,
                            },
                        )

                        # Persist TorchScript to disk if a path is configured
                        # and not present
                        ts_path = (
                            getattr(self.config, "torchscript_model_path", "") or ""
                        )
                        if ts_path:
                            try:
                                dirpath = os.path.dirname(ts_path)
                                if dirpath and not os.path.exists(dirpath):
                                    os.makedirs(dirpath, exist_ok=True)
                                torch.jit.save(self.model, ts_path)
                                try:
                                    os.chmod(ts_path, 0o644)
                                except Exception:
                                    # non-fatal if chmod fails on some platforms
                                    pass
                                self.logger.info(
                                    "saved_torchscript_model",
                                    extra={
                                        "component": "model_service",
                                        "destination": ts_path,
                                    },
                                )
                            except Exception:
                                self.logger.exception(
                                    "failed_to_save_torchscript_model"
                                )
                    except Exception:
                        self.logger.exception("failed_to_convert_model_to_torchscript")

            # Build preprocessing pipeline using configured input size
            input_size = getattr(self.config, "model_input_size", 224)
            # Resize to slightly larger than crop for better results
            resize_px = int(input_size * 1.14)
            self.transforms = transforms.Compose(
                [
                    transforms.Resize(resize_px),
                    transforms.CenterCrop(input_size),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                    ),
                ]
            )
            self.logger.info(
                "model_loaded",
                extra={"component": "model_service", "model": self.model_name},
            )
        except Exception:  # pragma: no cover - environments may not have torch
            self.logger.exception("failed_to_load_torch_model")
            self._has_torch = False
            self.model = None
            self.transforms = None

    def _load_labels(self) -> None:
        """Load ImageNet human-readable class labels.

        Priority:
        1. `self.config.model_path` if it points to a file named
           `imagenet_classes.txt` or a directory containing it
        2. Remote URL from PyTorch hub
        """
        try:
            # Only use config.model_path if provided; do not fall back to
            # repository files
            candidates = []
            if self.config.model_path:
                if os.path.isdir(self.config.model_path):
                    candidates.append(
                        os.path.join(self.config.model_path, "imagenet_classes.txt")
                    )
                else:
                    candidates.append(self.config.model_path)

            for path in candidates:
                if not path:
                    continue
                if os.path.isfile(path):
                    try:
                        with open(path, "r", encoding="utf-8") as fh:
                            lines = [
                                line.strip() for line in fh.readlines() if line.strip()
                            ]
                            if lines:
                                self.class_labels = lines
                                self.logger.info(
                                    "loaded_imagenet_labels_local",
                                    extra={
                                        "component": "model_service",
                                        "source": path,
                                    },
                                )
                                return
                    except Exception:
                        continue

            # fallback: try remote fetch
            try:
                import urllib.request

                with urllib.request.urlopen(
                    DEFAULT_IMAGENET_CLASSES_URL, timeout=5
                ) as resp:
                    data = resp.read().decode("utf-8")
                    lines = [line.strip() for line in data.splitlines() if line.strip()]
                    if lines:
                        self.class_labels = lines
                        self.logger.info(
                            "loaded_imagenet_labels_remote",
                            extra={
                                "component": "model_service",
                                "source": DEFAULT_IMAGENET_CLASSES_URL,
                            },
                        )
                        return
            except Exception:
                self.logger.warning("failed_to_fetch_imagenet_labels")
        except Exception:
            self.logger.exception("failed_to_load_imagenet_labels")

    async def predict(self, input_data: bytes, topk: int = 5) -> dict:
        """Run prediction asynchronously.

        `input_data` should be raw image bytes (JPEG/PNG). Returns a dict with
        keys `labels`, `confidences` and `model`.
        """
        if not self._has_torch or self.model is None or self.transforms is None:
            raise RuntimeError(
                "Model not available; ensure torch and torchvision are installed"
                " and the model is loaded"
            )
        return await asyncio.to_thread(self._predict_sync, input_data, topk)

    def _predict_sync(self, input_data: bytes, topk: int = 5) -> dict:
        """Synchronous prediction implementation using torch.

        Converts input bytes to a tensor, runs the model, applies softmax and
        returns top-k results. Labels are returned as human-readable names if
        available; otherwise fallback to `class_<idx>`.
        """
        import torch
        import torch.nn.functional as F

        try:
            image = Image.open(io.BytesIO(input_data)).convert("RGB")
        except Exception as exc:
            self.logger.exception("failed_to_open_image")
            raise ValueError("Invalid image file") from exc

        try:
            tensor = self.transforms(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(tensor)
                probs = F.softmax(outputs, dim=1).cpu().numpy()[0]

            # obtain topk
            topk_indices = probs.argsort()[-topk:][::-1]
            confidences: List[float] = [float(probs[int(i)]) for i in topk_indices]
            if self.class_labels and len(self.class_labels) > max(topk_indices):
                labels: List[str] = [self.class_labels[int(i)] for i in topk_indices]
            else:
                labels: List[str] = [f"class_{int(i)}" for i in topk_indices]

            return {
                "labels": labels,
                "confidences": confidences,
                "model": self.model_name,
            }
        except Exception as exc:
            self.logger.exception(
                "inference_error", extra={"component": "model_service"}
            )
            raise RuntimeError("Inference failed") from exc
