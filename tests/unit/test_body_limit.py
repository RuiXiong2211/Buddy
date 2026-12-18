import pytest
from fastapi import Request
from starlette.testclient import TestClient

from voice_agent.http import create_app
from voice_agent.http.middleware import MAX_REQUEST_BODY_BYTES

pytestmark = pytest.mark.unit

BASE_URL = "http://127.0.0.1:8765"
HEADERS = {"Origin": BASE_URL, "Cookie": "va_session=test-token"}


def make_client() -> TestClient:
    app = create_app(session_token="test-token")

    @app.post("/api/echo-size")
    async def echo_size(request: Request):
        body = await request.body()
        return {"size": len(body)}

    return TestClient(app, base_url=BASE_URL)


def test_body_under_the_limit_is_served():
    client = make_client()
    response = client.post("/api/echo-size", content=b"x" * 1024, headers=HEADERS)
    assert response.status_code == 200
    assert response.json() == {"size": 1024}


def test_declared_oversize_body_gets_413():
    client = make_client()
    big = b"x" * (MAX_REQUEST_BODY_BYTES + 1)
    response = client.post("/api/echo-size", content=big, headers=HEADERS)
    assert response.status_code == 413


def test_chunked_oversize_body_without_content_length_gets_413():
    client = make_client()

    def chunks():
        for _ in range(MAX_REQUEST_BODY_BYTES // (1024 * 1024) + 2):
            yield b"x" * (1024 * 1024)

    response = client.post("/api/echo-size", content=chunks(), headers=HEADERS)
    assert response.status_code == 413


def test_foreign_origin_is_still_rejected_before_the_size_check():
    client = make_client()
    response = client.post(
        "/api/echo-size",
        content=b"x" * (MAX_REQUEST_BODY_BYTES + 1),
        headers={"Origin": "http://evil.example", "Cookie": "va_session=test-token"},
    )
    assert response.status_code == 403
