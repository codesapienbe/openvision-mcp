import io

import pytest
from httpx import AsyncClient
from PIL import Image

from app.dependencies import get_batch_service
from app.main import app


class FakeBatchService:
    async def predict(self, input_bytes: bytes):
        return {"labels": ["test_label"], "confidences": [0.99], "model": "fake_model"}


@pytest.mark.asyncio
async def test_health_endpoint():
    async with AsyncClient(app=app, base_url="http://test") as ac:
        r = await ac.get("/health")
        assert r.status_code == 200
        j = r.json()
        assert j.get("status") == "ok"
        assert "uptime_seconds" in j


@pytest.mark.asyncio
async def test_predict_endpoint_with_fake_batch(monkeypatch):
    # override dependency to use fake batch service
    app.dependency_overrides[get_batch_service] = lambda: FakeBatchService()

    img = Image.new("RGB", (10, 10), color=(0, 255, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    async with AsyncClient(app=app, base_url="http://test") as ac:
        files = {"file": ("test.jpg", buf, "image/jpeg")}
        r = await ac.post("/v1/predict", files=files)
        assert r.status_code == 200
        j = r.json()
        assert j["labels"] == ["test_label"]
        assert j["model"] == "fake_model"

    app.dependency_overrides.pop(get_batch_service, None)
