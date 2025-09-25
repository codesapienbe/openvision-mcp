import hashlib
import os
import tempfile
import time
from datetime import datetime
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.dependencies import (
    get_batch_service,
    get_cache_service,
    get_image_service,
    get_model_service,
    get_stats_service,
)
from app.models.responses import PredictResponse
from app.utils.logging import get_logger

router = APIRouter(prefix="/v1")


@router.post("/predict", response_model=PredictResponse, status_code=status.HTTP_200_OK)
async def predict(
    file: UploadFile = File(...),
    image_service=Depends(get_image_service),
    model_service=Depends(get_model_service),
    batch_service=Depends(get_batch_service),
    stats_service=Depends(get_stats_service),
    cache_service=Depends(get_cache_service),
) -> PredictResponse:
    """
    Accept an image file, validate, preprocess and run model inference
    using batching.
    """
    start = time.time()
    logger = get_logger("robovision.inference")
    try:
        # enforce allowed content types early to avoid processing invalid uploads
        allowed_types = getattr(image_service.config, "allowed_image_types", None) or [
            "image/jpeg",
            "image/png",
            "image/webp",
        ]
        content_type = getattr(file, "content_type", None)
        if content_type not in allowed_types:
            stats_service.increment_request(success=False)
            logger.warning(
                "unsupported_media_type",
                extra={"component": "inference", "content_type": content_type},
            )
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Unsupported media type",
            )

        # read only up to configured max + 1 to detect oversized payloads without
        # loading arbitrarily large files into memory
        max_bytes = int(image_service.config.max_image_size_mb) * 1024 * 1024
        content = await file.read(max_bytes + 1)
        if len(content) > max_bytes:
            stats_service.increment_request(success=False)
            logger.warning(
                "payload_too_large",
                extra={"component": "inference", "size": len(content)},
            )
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="Image exceeds maximum allowed size",
            )

        # validate image bytes (will raise ValueError for invalid images)
        await image_service.validate_image_bytes(content)

        # compute cache key on original bytes
        key = hashlib.sha256(content).hexdigest()
        cached = cache_service.get(key)
        if cached is not None:
            logger.info("cache_hit", extra={"component": "inference"})
            stats_service.increment_request(success=True)
            elapsed_ms = (time.time() - start) * 1000.0
            stats_service.record_inference_time(elapsed_ms)
            return PredictResponse(**cached)

        # run batched inference
        result = await batch_service.predict(content)

        # cache result for short TTL
        try:
            cache_service.set(key, result)
        except Exception:
            logger.exception("cache_set_failed")

        # record success metrics
        stats_service.increment_request(success=True)
        elapsed_sec = time.time() - start
        stats_service.record_inference_time(elapsed_sec * 1000.0)

        prediction = {
            "prediction_id": str(uuid4()),
            "filename": getattr(file, "filename", None),
            "labels": result.get("labels", []),
            "confidences": result.get("confidences", []),
            "model": result.get("model"),
            "inference_time_seconds": elapsed_sec,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }

        return PredictResponse(**prediction)

    except ValueError as exc:
        stats_service.increment_request(success=False)
        logger.warning(
            "invalid_input", extra={"component": "inference", "message": str(exc)}
        )
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    except RuntimeError as exc:
        stats_service.increment_request(success=False)
        logger.error(
            "model_unavailable", extra={"component": "inference", "message": str(exc)}
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )

    except Exception:  # pragma: no cover - unexpected
        stats_service.increment_request(success=False)
        logger.exception("inference_failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        )

    finally:
        try:
            await file.close()
        except Exception:
            pass
        # attempt to cleanup underlying tempfile if the UploadFile spilled to disk
        try:
            underlying = getattr(file, "file", None)
            if underlying is not None:
                tmpname = getattr(underlying, "name", None)
                if tmpname:
                    tmpdir = tempfile.gettempdir()
                    # only unlink files that live in the system temp dir
                    if isinstance(tmpname, str) and tmpname.startswith(tmpdir):
                        try:
                            underlying.close()
                        except Exception:
                            pass
                        try:
                            if os.path.exists(tmpname):
                                os.remove(tmpname)
                        except Exception:
                            pass
        except Exception:
            pass
