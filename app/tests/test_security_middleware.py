"""Tests for security headers, request body size limit, and liveness/readiness probes."""

import logging

import pytest
from httpx import ASGITransport, AsyncClient

from src.adapters.inbound.http.middleware import UnhandledErrorMiddleware
from src.main import create_app
from tests.conftest import (
    MockClusteringPort,
    MockCoordinatesStoragePort,
    MockDimensionalityReductionPort,
    MockEmbeddingPort,
    MockEvaluationPort,
    MockFaithfulnessPort,
    MockLLMPort,
    MockQueryStoragePort,
    MockRerankerPort,
    MockVectorStorePort,
)


def build_app(sample_chunks, vector_store=None):
    """Create a test app, optionally with a custom vector store."""
    return create_app(
        embedding=MockEmbeddingPort(),
        vector_store=vector_store or MockVectorStorePort(chunks=sample_chunks),
        llm=MockLLMPort(),
        faithfulness=MockFaithfulnessPort(),
        reranker=MockRerankerPort(),
        evaluator=MockEvaluationPort(),
        query_storage=MockQueryStoragePort(),
        coordinates_storage=MockCoordinatesStoragePort(),
        dim_reducer=MockDimensionalityReductionPort(),
        clusterer=MockClusteringPort(),
    )


class FailingVectorStore(MockVectorStorePort):
    """Vector store whose stats call fails, simulating an unreachable database."""

    async def get_stats(self) -> dict:
        raise ConnectionError("database unreachable")


class TestSecurityHeaders:
    """All responses must carry baseline security headers."""

    async def test_headers_present_on_responses(self, client):
        response = await client.get("/health")

        assert response.status_code == 200
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["referrer-policy"] == "strict-origin-when-cross-origin"

    async def test_hsts_absent_in_development(self, client):
        response = await client.get("/health")

        assert "strict-transport-security" not in response.headers

    async def test_hsts_present_in_production(self, monkeypatch, sample_chunks):
        monkeypatch.setenv("ENVIRONMENT", "production")
        app = build_app(sample_chunks)

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            response = await c.get("/health")

        assert response.headers["strict-transport-security"] == (
            "max-age=63072000; includeSubDomains"
        )

    async def test_headers_present_on_error_responses(self, client):
        response = await client.get("/query/nonexistent-id/explanation")

        assert response.status_code == 401
        assert response.headers["x-content-type-options"] == "nosniff"


class TestBodySizeLimit:
    """Requests larger than the configured limit are rejected with 413."""

    @pytest.fixture
    async def small_limit_client(self, monkeypatch, sample_chunks):
        monkeypatch.setenv("MAX_REQUEST_BODY_BYTES", "200")
        app = build_app(sample_chunks)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            yield c

    async def test_oversized_body_rejected(self, small_limit_client):
        payload = {"question": "x" * 500}

        response = await small_limit_client.post("/query", json=payload)

        assert response.status_code == 413
        assert response.json()["error"] == "request_too_large"

    async def test_body_within_limit_accepted(self, small_limit_client):
        response = await small_limit_client.post("/query", json={"question": "Hi?"})

        assert response.status_code == 200

    async def test_default_limit_allows_normal_queries(self, client):
        response = await client.post("/query", json={"question": "What is self-attention?"})

        assert response.status_code == 200

    async def test_chunked_body_cannot_bypass_the_limit(self, small_limit_client):
        """A chunked request sends no Content-Length, so the header check alone misses it.

        Starlette buffers the whole body to parse JSON, so an unbounded chunked
        upload is a memory-exhaustion vector on an endpoint reachable pre-auth.
        """

        async def oversized_chunks():
            for _ in range(10):
                yield b"x" * 100

        response = await small_limit_client.post(
            "/query",
            content=oversized_chunks(),
            headers={"Content-Type": "application/json"},
        )

        assert response.status_code == 413
        assert response.json()["error"] == "request_too_large"


class TestQuestionLengthLimit:
    """The question field itself must be bounded, not just the envelope."""

    async def test_absurdly_long_question_is_rejected(self, client):
        """Without a max_length a ~1MB question is embedded, sent to Claude, and stored."""
        response = await client.post("/query", json={"question": "x" * 100_000})

        assert response.status_code == 422

    async def test_reasonable_question_is_accepted(self, client):
        response = await client.post("/query", json={"question": "What is self-attention?" * 20})

        assert response.status_code == 200

    async def test_empty_question_is_rejected(self, client):
        response = await client.post("/query", json={"question": "   "})

        assert response.status_code == 422

    async def test_paper_ids_list_is_bounded(self, client):
        response = await client.post(
            "/query",
            json={
                "question": "What is self-attention?",
                "paper_ids": [f"p-{i}" for i in range(200)],
            },
        )

        assert response.status_code == 422


class TestProbes:
    """Liveness and readiness endpoints for orchestration health checks."""

    async def test_live_returns_alive(self, client):
        response = await client.get("/live")

        assert response.status_code == 200
        assert response.json() == {"status": "alive"}

    async def test_ready_when_database_reachable(self, client):
        response = await client.get("/ready")

        assert response.status_code == 200
        assert response.json() == {"status": "ready"}

    async def test_ready_returns_503_when_database_unreachable(self, sample_chunks):
        app = build_app(sample_chunks, vector_store=FailingVectorStore())

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            response = await c.get("/ready")

        assert response.status_code == 503
        assert response.json() == {"status": "not_ready"}


class TestUnhandledErrors:
    """An unhandled exception must still produce a response the browser can read.

    Starlette runs `exception_handler(Exception)` in its outermost layer, so a
    500 built there skips CORSMiddleware. The browser then reports a CORS
    failure, and the frontend cannot tell a server error from a dead network.
    """

    ORIGIN = "http://localhost:3000"

    @pytest.fixture
    async def failing_client(self, sample_chunks):
        app = build_app(sample_chunks, vector_store=FailingVectorStore())
        # Default transport: if the exception escaped the app, the test would fail
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            yield c

    async def test_500_carries_cors_header_for_allowed_origin(self, failing_client):
        response = await failing_client.get("/health", headers={"Origin": self.ORIGIN})

        assert response.status_code == 500
        assert response.headers["access-control-allow-origin"] == self.ORIGIN
        assert response.json()["error"] == "internal_error"

    async def test_500_carries_security_headers(self, failing_client):
        response = await failing_client.get("/health", headers={"Origin": self.ORIGIN})

        assert response.headers["x-content-type-options"] == "nosniff"

    async def test_500_hides_exception_text_in_production(self, monkeypatch, sample_chunks):
        monkeypatch.setenv("ENVIRONMENT", "production")
        app = build_app(sample_chunks, vector_store=FailingVectorStore())
        transport = ASGITransport(app=app)

        async with AsyncClient(transport=transport, base_url="http://test") as c:
            response = await c.get("/health")

        assert response.status_code == 500
        assert "database unreachable" not in response.text

    async def test_500_shows_exception_text_in_development(self, failing_client):
        response = await failing_client.get("/health")

        assert "database unreachable" in response.json()["message"]


class TestUnhandledErrorMiddlewareEdges:
    """The paths a full app request does not reach: a failure mid-response,
    and scopes that are not HTTP."""

    HTTP_SCOPE = {"type": "http", "path": "/stream", "method": "GET", "headers": []}

    @staticmethod
    async def _receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def test_failure_after_response_start_is_reraised(self):
        sent: list[dict] = []

        async def streaming_app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            raise ConnectionError("stream broke")

        async def send(message):
            sent.append(message)

        middleware = UnhandledErrorMiddleware(streaming_app)

        with pytest.raises(ConnectionError):
            await middleware(self.HTTP_SCOPE, self._receive, send)

        # A second response start would be a protocol error
        assert [m["type"] for m in sent] == ["http.response.start"]

    async def test_failure_after_response_start_is_left_to_the_server_to_log(self, caplog):
        async def streaming_app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            raise ConnectionError("stream broke")

        async def send(message):
            pass

        middleware = UnhandledErrorMiddleware(streaming_app)

        with caplog.at_level(logging.ERROR), pytest.raises(ConnectionError):
            await middleware(self.HTTP_SCOPE, self._receive, send)

        # Starlette and uvicorn log the re-raised exception; logging here too
        # would print the same traceback twice
        assert not caplog.records

    async def test_non_http_scope_is_passed_through_untouched(self):
        async def websocket_app(scope, receive, send):
            raise ConnectionError("websocket failure")

        async def send(message):
            raise AssertionError("middleware must not send on a non-HTTP scope")

        middleware = UnhandledErrorMiddleware(websocket_app)

        with pytest.raises(ConnectionError):
            await middleware({"type": "websocket", "path": "/ws"}, self._receive, send)
