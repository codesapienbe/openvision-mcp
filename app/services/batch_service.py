"""Batch inference service to improve throughput by batching inputs.

This service collects incoming inference requests and runs them as a single
batch on the model to increase GPU/CPU utilization efficiency.
"""

from __future__ import annotations

import asyncio
import io
import logging
import time
from typing import Any


class BatchService:
    """Collects inputs into batches and runs model inference.

    If the underlying ModelService does not have torch available the batcher
    falls back to calling the model service per-request.
    """

    def __init__(
        self,
        model_service: Any,
        logger: logging.Logger,
        batch_size: int = 8,
        batch_timeout: float = 0.05,
        topk: int = 5,
    ) -> None:
        self.model_service = model_service
        self.logger = logger
        self.batch_size = batch_size
        self.batch_timeout = batch_timeout
        self.topk = topk
        # optional metrics dict (set by app startup if prometheus available)
        self.metrics: dict | None = None

        self._queue: asyncio.Queue = asyncio.Queue()
        self._task: asyncio.Task | None = None
        self._stopped = False

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._worker())

    async def stop(self) -> None:
        self._stopped = True
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except Exception:
                pass

    async def predict(self, input_bytes: bytes) -> dict:
        """Enqueue an inference request and await the result.

        Falls back to ModelService.predict if batching isn't available.
        """
        if not getattr(self.model_service, "_has_torch", False):
            # fallback to single-request inference
            return await self.model_service.predict(input_bytes, topk=self.topk)

        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        await self._queue.put((input_bytes, fut))
        return await fut

    async def _worker(self) -> None:
        import numpy as np
        import torch

        try:
            while not self._stopped:
                batch: list[tuple[bytes, asyncio.Future]] = []
                try:
                    # wait for first item
                    item = await self._queue.get()
                    batch.append(item)

                    # update queue gauge if available
                    try:
                        if (
                            self.metrics
                            and self.metrics.get("batch_queue_gauge") is not None
                        ):
                            g = self.metrics.get("batch_queue_gauge")
                            model_label = (
                                getattr(self.model_service, "model_name", "unknown")
                                or "unknown"
                            )
                            try:
                                if g is not None:
                                    g.labels(model=model_label).set(self._queue.qsize())
                            except Exception:
                                # metric update failure should not break processing
                                pass
                    except Exception:
                        pass

                    start_time = asyncio.get_event_loop().time()
                    # try to gather up to batch_size items
                    while len(batch) < self.batch_size:
                        timeout = max(
                            0,
                            self.batch_timeout
                            - (asyncio.get_event_loop().time() - start_time),
                        )
                        try:
                            item = await asyncio.wait_for(self._queue.get(), timeout)
                            batch.append(item)
                        except asyncio.TimeoutError:
                            break

                    # prepare tensors using model_service.transforms
                    tensors = []
                    # Offload PIL image loading and transforms to the thread pool so
                    # the event loop is not blocked by CPU-bound image processing.
                    for b, _ in batch:
                        try:
                            from PIL import Image

                            # load image in a thread
                            img = await asyncio.to_thread(
                                lambda data=b: Image.open(io.BytesIO(data)).convert(
                                    "RGB"
                                )
                            )
                            # apply transforms in a thread
                            tensor = await asyncio.to_thread(
                                self.model_service.transforms, img
                            )
                            tensors.append(tensor)
                        except Exception:
                            tensors.append(None)

                    # if any tensor failed, resolve those with error
                    valid_indices = [i for i, t in enumerate(tensors) if t is not None]
                    if not valid_indices:
                        for _, fut in batch:
                            if not fut.done():
                                fut.set_exception(RuntimeError("Invalid image input"))
                        continue

                    batch_tensors = [tensors[i] for i in valid_indices]
                    batch_tensor = torch.stack(batch_tensors).to(
                        self.model_service.device
                    )

                    # run inference in a thread to avoid blocking the event loop
                    batch_start = time.time()

                    def _run_inference(tensor_input):
                        with torch.no_grad():
                            outputs = self.model_service.model(tensor_input)
                            return (
                                torch.nn.functional.softmax(outputs, dim=1)
                                .cpu()
                                .numpy()
                            )

                    probs = await asyncio.to_thread(_run_inference, batch_tensor)
                    batch_elapsed = time.time() - batch_start

                    # record histogram per-sample if available
                    try:
                        if (
                            self.metrics
                            and self.metrics.get("inference_histogram") is not None
                        ):
                            hist = self.metrics.get("inference_histogram")
                            model_label = (
                                getattr(self.model_service, "model_name", "unknown")
                                or "unknown"
                            )
                            per_sample = batch_elapsed / max(1, len(valid_indices))
                            for _ in range(len(valid_indices)):
                                try:
                                    if hist is not None:
                                        hist.labels(model=model_label).observe(
                                            per_sample
                                        )
                                except Exception:
                                    pass
                    except Exception:
                        pass

                    # fill results back to futures
                    vi = 0
                    for idx, (b, fut) in enumerate(batch):
                        if tensors[idx] is None:
                            if not fut.done():
                                fut.set_exception(RuntimeError("Invalid image input"))
                            continue
                        arr = probs[vi]
                        topk_indices = arr.argsort()[-self.topk :][::-1]
                        confidences = [float(arr[int(i)]) for i in topk_indices]
                        if getattr(self.model_service, "class_labels", None) and len(
                            self.model_service.class_labels
                        ) > max(topk_indices):
                            labels = [
                                self.model_service.class_labels[int(i)]
                                for i in topk_indices
                            ]
                        else:
                            labels = [f"class_{int(i)}" for i in topk_indices]
                        result = {
                            "labels": labels,
                            "confidences": confidences,
                            "model": self.model_service.model_name,
                        }
                        if not fut.done():
                            fut.set_result(result)
                        vi += 1
                except Exception:
                    self.logger.exception("batch_worker_error")
                    # set exception for any pending futures in this batch
                    for _, fut in batch:
                        if not fut.done():
                            fut.set_exception(RuntimeError("Batch inference failed"))
        except asyncio.CancelledError:
            pass
        except Exception:
            self.logger.exception("batch_worker_fatal")
