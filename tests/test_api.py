import os
import sys
from types import SimpleNamespace as NS
from unittest import mock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ["OPENAI_API_KEY"] = "not-a-real-key"
with mock.patch("google.cloud.vision.ImageAnnotatorClient"), \
        mock.patch.dict(os.environ, {"GOOGLE_APPLICATION_CREDENTIALS_JSON": ""}):
    import main
import rate_limit
from google.cloud import vision
from rate_limit import RateLimiter

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 50
SITE = "https://ingredienthealthcheck.netlify.app"


@pytest.fixture
def calls(monkeypatch):
    seen = {"vision": 0, "ai": 0}

    def annotate(request):
        seen["vision"] += 1
        return vision.AnnotateImageResponse(
            text_annotations=[{"description": "Sugar, salt"}],
            label_annotations=[{"description": "Food", "score": 0.95}])

    def create(**kwargs):
        seen["ai"] += 1
        assert "Sugar, salt" in kwargs["messages"][1]["content"]
        return NS(choices=[NS(message=NS(content="Looks fine."))])

    monkeypatch.setattr(main, "vision_client", NS(annotate_image=annotate))
    monkeypatch.setattr(main, "openai_client", NS(chat=NS(completions=NS(create=create))))
    monkeypatch.setattr(rate_limit, "limiter", RateLimiter(3, 100))
    return seen


def send(data, **kwargs):
    return TestClient(main.app).post("/", files={"image_file": ("a.png", data, "image/png")},
                                     headers={"Origin": SITE}, **kwargs)


def test_analyses_a_label(calls):
    r = send(PNG)
    assert r.json() == {"summary": "Looks fine.", "raw_text_detected": "Sugar, salt",
                        "detected_labels": ["Food (Score: 0.95)"]}


def test_rejects_large_and_fake_images_before_paying(calls):
    big = send(PNG + b"0" * (11 * 1024 * 1024))
    assert big.status_code == 413 and big.headers["access-control-allow-origin"] == SITE
    just_over = send(PNG + b"0" * (main.MAX_IMAGE_BYTES - len(PNG) + 1))
    assert just_over.status_code == 413
    assert send(b"<html>not an image</html>").status_code == 415
    assert calls == {"vision": 0, "ai": 0}


def test_upload_size_must_be_declared(calls):
    r = TestClient(main.app).post("/", content=iter([b"x"]), headers={"Content-Type": "multipart/form-data; boundary=x"})
    assert r.status_code == 411


def test_limit(calls):
    assert [send(PNG).status_code for _ in range(4)] == [200, 200, 200, 429]
    assert calls["ai"] == 3


def test_errors_hide_internal_details(calls, monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(main, "openai_client", NS(chat=NS(completions=NS(create=fail))))
    r = send(PNG)
    assert r.status_code == 502 and "secret" not in r.text


def test_other_websites_are_not_allowed(calls):
    r = TestClient(main.app).options("/", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in r.headers


def test_rate_limits():
    now = [0.0]
    limiter = RateLimiter(2, 3, clock=lambda: now[0])
    limiter.check("a")
    limiter.check("a")
    with pytest.raises(HTTPException):
        limiter.check("a")          # per-client limit
    limiter.check("b")
    now[0] = 61
    with pytest.raises(HTTPException):
        limiter.check("c")          # daily limit
    now[0] = 86401
    limiter.check("a")
