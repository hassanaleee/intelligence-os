"""
Comprehensive verification suite for Intelligence OS Enterprise Upgrades (Phases 1-8):
- Multi-tenancy, memberships, RBAC (ADMIN/MEMBER/VIEWER), org switching, X-Organization-ID
- Async worker tasks (ARQ task lock, retry, dead-letter queue), batch upload, retry endpoint
- Document SHA-256 deduplication and versioning
- LLM provider abstraction (Ollama, vLLM/OpenAI-compatible, streaming SSE, retries)
- Metadata-filtered hybrid search & tenant-isolated Redis caching with epoch invalidation
- Health/readiness/liveness probes, Prometheus /metrics, X-Request-ID, JSON log redaction
- Alembic migration 0008 PostgreSQL RLS SQL verification
"""

from io import BytesIO
import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch
import uuid
from arq import Retry
import httpx
import pytest
import pytest_asyncio
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.api.deps import get_db
from app.core import database as db_module
from app.core.logging import JsonLogFormatter, org_id_ctx, request_id_ctx
from app.core.redis import MockRedis
from app.llm.base import LLMGenerationConfig, LLMMessage, LLMResponse, LLMStreamChunk
from app.llm.factory import get_llm_provider
from app.llm.ollama_provider import OllamaProvider
from app.llm.openai_compatible_provider import OpenAICompatibleProvider
from app.main import app
from app.models import Base
from app.services.cache_service import CacheService
from app.services.embedding_service import EmbeddingService
from app.services.rag_service import RAGService
from app.services.retrieval_service import SearchResultItem
from app.workers.tasks import DLQ_DOCUMENTS_KEY, process_document_task


def make_pdf(title_line: str, body_line: str) -> bytes:
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(72, 750, title_line)
    c.setFont("Helvetica", 10)
    c.drawString(72, 720, body_line)
    c.showPage()
    c.save()
    buf.seek(0)
    return buf.getvalue()


@pytest_asyncio.fixture
async def test_client(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("RERANKER_PROVIDER", "deterministic")

    test_engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    db_module._attach_sqlite_pragmas(test_engine.sync_engine)
    TestingSessionLocal = async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    db_module.set_session_factory(TestingSessionLocal)

    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async def override_get_db():
        async with TestingSessionLocal() as session:
            try:
                yield session
            finally:
                await session.close()

    app.dependency_overrides[get_db] = override_get_db

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        yield client, TestingSessionLocal

    app.dependency_overrides.clear()
    await test_engine.dispose()


@pytest.mark.asyncio
async def test_multi_tenancy_rbac_and_org_switching(test_client):
    client, _ = test_client

    # Register Org A & Admin A
    res_a = await client.post(
        "/api/v1/auth/register-org",
        json={
            "org_name": "Alpha Corp",
            "org_slug": "alpha-corp",
            "admin_email": "admin@alpha.io",
            "admin_password": "Password123!",
        },
    )
    assert res_a.status_code == 201
    token_a = res_a.json()["access_token"]
    org_a_id = res_a.json()["organization"]["id"]
    headers_a = {"Authorization": f"Bearer {token_a}"}

    # Register Org B
    res_b = await client.post(
        "/api/v1/auth/register-org",
        json={
            "org_name": "Beta Corp",
            "org_slug": "beta-corp",
            "admin_email": "admin@beta.io",
            "admin_password": "Password123!",
        },
    )
    assert res_b.status_code == 201
    org_b_id = res_b.json()["organization"]["id"]

    # Create VIEWER user in Org A
    res_viewer = await client.post(
        "/api/v1/org/users",
        json={"email": "viewer@alpha.io", "password": "Password123!", "role": "VIEWER"},
        headers=headers_a,
    )
    assert res_viewer.status_code == 201
    viewer_id = res_viewer.json()["id"]

    login_viewer = await client.post(
        "/api/v1/auth/login",
        json={"email": "viewer@alpha.io", "password": "Password123!"},
    )
    assert login_viewer.status_code == 200
    viewer_headers = {"Authorization": f"Bearer {login_viewer.json()['access_token']}"}

    # VIEWER can read docs/users/search, but cannot upload or create conversations
    assert (await client.get("/api/v1/documents", headers=viewer_headers)).status_code == 200
    assert (await client.get("/api/v1/org/users", headers=viewer_headers)).status_code == 200
    upload_forbidden = await client.post(
        "/api/v1/documents/upload",
        files={"file": ("v.pdf", make_pdf("# T", "Body"), "application/pdf")},
        headers=viewer_headers,
    )
    assert upload_forbidden.status_code == 403

    conv_forbidden = await client.post(
        "/api/v1/chat/conversations",
        json={"title": "Blocked"},
        headers=viewer_headers,
    )
    assert conv_forbidden.status_code == 403

    # Admin updates viewer -> MEMBER and updates org name
    patch_org = await client.patch(
        "/api/v1/org", json={"name": "Alpha Enterprise"}, headers=headers_a
    )
    assert patch_org.status_code == 200
    assert patch_org.json()["name"] == "Alpha Enterprise"

    patch_user = await client.patch(
        f"/api/v1/org/users/{viewer_id}",
        json={"role": "MEMBER"},
        headers=headers_a,
    )
    assert patch_user.status_code == 200
    assert patch_user.json()["role"] == "MEMBER"

    # Admin A cannot access Org B via X-Organization-ID header without membership
    cross_header = {**headers_a, "X-Organization-ID": org_b_id}
    assert (await client.get("/api/v1/documents", headers=cross_header)).status_code == 403

    # Admin A creates a second org and switches to it
    res_org2 = await client.post(
        "/api/v1/org",
        json={"name": "Alpha Labs", "slug": "alpha-labs"},
        headers=headers_a,
    )
    assert res_org2.status_code == 201
    org2_id = res_org2.json()["id"]

    orgs_list = await client.get("/api/v1/auth/organizations", headers=headers_a)
    assert orgs_list.status_code == 200
    assert {m["org_id"] for m in orgs_list.json()} == {org_a_id, org2_id}

    switch_res = await client.post(
        "/api/v1/auth/switch-org",
        json={"org_id": org2_id},
        headers=headers_a,
    )
    assert switch_res.status_code == 200
    assert switch_res.json()["organization"]["id"] == org2_id


@pytest.mark.asyncio
async def test_batch_upload_deduplication_versioning_and_metadata_search(test_client):
    client, _ = test_client

    reg = await client.post(
        "/api/v1/auth/register-org",
        json={
            "org_name": "Gamma AI",
            "org_slug": "gamma-ai",
            "admin_email": "admin@gamma.ai",
            "admin_password": "Password123!",
        },
    )
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    pdf_v1 = make_pdf("# POLICY V1", "Vacation policy allows 15 days paid leave annually.")
    pdf_other = make_pdf("# SECURITY", "All endpoints require signed JWT bearer credentials.")

    # Batch upload
    batch_res = await client.post(
        "/api/v1/documents/upload/batch",
        files=[
            ("files", ("handbook.pdf", pdf_v1, "application/pdf")),
            ("files", ("security.pdf", pdf_other, "application/pdf")),
        ],
        headers=headers,
    )
    assert batch_res.status_code == 202
    batch_data = batch_res.json()
    assert batch_data["total_submitted"] == 2
    assert batch_data["deduplicated_count"] == 0
    doc_v1_id = batch_data["documents"][0]["id"]

    # Duplicate content upload is deduplicated
    dup_res = await client.post(
        "/api/v1/documents/upload",
        files={"file": ("handbook_copy.pdf", pdf_v1, "application/pdf")},
        headers=headers,
    )
    assert dup_res.status_code == 202
    assert dup_res.json()["deduplicated"] is True
    assert dup_res.json()["id"] == doc_v1_id

    # Upload modified content with same title -> version 2
    pdf_v2 = make_pdf("# POLICY V2", "Vacation policy allows 22 days paid leave annually.")
    v2_res = await client.post(
        "/api/v1/documents/upload",
        files={"file": ("handbook.pdf", pdf_v2, "application/pdf")},
        headers=headers,
    )
    assert v2_res.status_code == 202
    assert v2_res.json()["version"] == 2
    assert v2_res.json()["deduplicated"] is False
    doc_v2_id = v2_res.json()["id"]

    # Verify v1 was superseded (is_latest=False)
    v1_detail = (await client.get(f"/api/v1/documents/{doc_v1_id}", headers=headers)).json()
    v2_detail = (await client.get(f"/api/v1/documents/{doc_v2_id}", headers=headers)).json()
    assert v1_detail["is_latest"] is False
    assert v2_detail["is_latest"] is True
    assert v2_detail["parent_document_id"] == doc_v1_id

    # Search with latest_only=True returns v2 (22 days), not v1 (15 days)
    search_latest = await client.post(
        "/api/v1/search",
        json={"query": "Vacation policy paid leave days", "top_k": 5, "latest_only": True},
        headers=headers,
    )
    assert search_latest.status_code == 200
    contents = " ".join(r["content"] for r in search_latest.json()["results"])
    assert "22 days" in contents
    assert "15 days" not in contents

    # Metadata filter by section_heading
    filtered = await client.post(
        "/api/v1/search",
        json={
            "query": "credentials",
            "top_k": 5,
            "section_heading": "SECURITY",
        },
        headers=headers,
    )
    assert filtered.status_code == 200
    assert all(r["document_title"] == "security.pdf" for r in filtered.json()["results"])


@pytest.mark.asyncio
async def test_arq_worker_task_lock_retry_and_dlq(monkeypatch):
    mock_redis = MockRedis()
    monkeypatch.setattr("app.services.cache_service.cache_service._client", AsyncMock(return_value=mock_redis))
    monkeypatch.setattr("app.workers.tasks.get_redis_client", AsyncMock(return_value=mock_redis))

    doc_id = str(uuid.uuid4())
    org_id = str(uuid.uuid4())

    # 1. Duplicate lock prevents concurrent processing
    await mock_redis.set(f"ios:v1:lock:doc:{org_id}:{doc_id}", "1", ex=60, nx=True)
    res_locked = await process_document_task({"job_try": 1}, doc_id, org_id)
    assert res_locked["status"] == "skipped_locked"
    await mock_redis.delete(f"ios:v1:lock:doc:{org_id}:{doc_id}")

    # 2. Transient exception triggers arq.Retry on attempt 1
    with patch(
        "app.workers.tasks.process_document_pipeline",
        new=AsyncMock(side_effect=RuntimeError("Transient DB blip")),
    ):
        with pytest.raises(Retry):
            await process_document_task({"job_try": 1}, doc_id, org_id)

        # 3. Exhausted retries record in DLQ
        res_failed = await process_document_task({"job_try": 3}, doc_id, org_id)
        assert res_failed["status"] == "failed"
        assert await mock_redis.llen(DLQ_DOCUMENTS_KEY) == 1


@pytest.mark.asyncio
async def test_llm_provider_abstraction_and_streaming(test_client):
    client, _ = test_client

    # Factory resolution
    assert isinstance(get_llm_provider("ollama", model="llama3.2:1b"), OllamaProvider)
    vllm = get_llm_provider("vllm", model="meta-llama/Llama-3.2-1B-Instruct", base_url="http://vllm:8001/v1")
    assert isinstance(vllm, OpenAICompatibleProvider)
    assert vllm.provider_name == "vllm"
    assert get_llm_provider("mock") is None

    # Mocked Ollama HTTP generate & stream
    mock_http_response = MagicMock()
    mock_http_response.status_code = 200
    mock_http_response.json.return_value = {
        "message": {"content": "Palladium catalyzes fusion [Source 1]."},
        "prompt_eval_count": 20,
        "eval_count": 8,
        "done_reason": "stop",
    }

    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=mock_http_response)):
        provider = OllamaProvider(base_url="http://127.0.0.1:11434", default_model="llama3.2:1b")
        resp = await provider.generate([LLMMessage(role="user", content="hi")])
        assert "Palladium" in resp.content
        assert resp.provider == "ollama"

    # Custom provider injection into RAGService (generate + stream)
    class FakeProvider:
        provider_name = "fake"

        async def generate(self, messages, config=None):
            return LLMResponse(
                content="The Arc Reactor uses palladium [Source 1].",
                model="fake-1b",
                provider="fake",
            )

        async def stream(self, messages, config=None):
            yield LLMStreamChunk(delta="The Arc Reactor ")
            yield LLMStreamChunk(delta="uses palladium [Source 1].", done=True)

    rag = RAGService(llm_provider=FakeProvider())
    candidate = SearchResultItem(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_title="arc.pdf",
        page_number=1,
        section_heading="Core",
        content="The Arc Reactor uses palladium core containment.",
        score=0.9,
        rerank_score=0.95,
    )
    gen_res = await rag.generate_rag_response("core?", "core?", [candidate])
    assert "palladium" in gen_res["answer"].lower()
    assert len(gen_res["citations"]) == 1

    streamed = [ev async for ev in rag.stream_rag_response("core?", "core?", [candidate])]
    tokens = "".join(e["delta"] for e in streamed if e["type"] == "token")
    assert "palladium" in tokens
    assert streamed[-1]["type"] == "final"

    # End-to-end SSE streaming chat endpoint
    reg = await client.post(
        "/api/v1/auth/register-org",
        json={
            "org_name": "Stream Org",
            "org_slug": "stream-org",
            "admin_email": "stream@org.io",
            "admin_password": "Password123!",
        },
    )
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
    await client.post(
        "/api/v1/documents/upload",
        files={"file": ("spec.pdf", make_pdf("# SPEC", "Project code is STRM-001."), "application/pdf")},
        headers=headers,
    )
    conv_res = await client.post("/api/v1/chat/conversations", json={"title": "SSE"}, headers=headers)
    conv_id = conv_res.json()["id"]

    sse_res = await client.post(
        f"/api/v1/chat/conversations/{conv_id}/messages/stream",
        json={"question": "What is the project code?"},
        headers=headers,
    )
    assert sse_res.status_code == 200
    assert "text/event-stream" in sse_res.headers["content-type"]
    assert '"type": "done"' in sse_res.text


@pytest.mark.asyncio
async def test_redis_cache_isolation_and_epoch_invalidation():
    mock_redis = MockRedis()
    cache = CacheService(enabled=True)
    cache._client = AsyncMock(return_value=mock_redis)

    org_a = uuid.uuid4()
    org_b = uuid.uuid4()

    item_a = [{"chunk_id": str(uuid.uuid4()), "document_id": str(uuid.uuid4()), "document_title": "A.pdf", "content": "Secret A", "score": 0.9}]
    item_b = [{"chunk_id": str(uuid.uuid4()), "document_id": str(uuid.uuid4()), "document_title": "B.pdf", "content": "Secret B", "score": 0.9}]

    await cache.set_retrieval_results(org_a, "project code", 5, 0.5, item_a)
    await cache.set_retrieval_results(org_b, "project code", 5, 0.5, item_b)

    got_a = await cache.get_retrieval_results(org_a, "project code", 5, 0.5)
    got_b = await cache.get_retrieval_results(org_b, "project code", 5, 0.5)
    assert got_a[0]["content"] == "Secret A"
    assert got_b[0]["content"] == "Secret B"

    # Invalidating Org A epoch clears Org A cache without touching Org B
    await cache.bump_org_doc_epoch(org_a)
    assert await cache.get_retrieval_results(org_a, "project code", 5, 0.5) is None
    assert (await cache.get_retrieval_results(org_b, "project code", 5, 0.5))[0]["content"] == "Secret B"

    # Embedding cache round-trip
    await cache.set_embeddings_batch("local", "all-MiniLM", ["hello"], [[0.1, 0.2]])
    hits = await cache.get_embeddings_batch("local", "all-MiniLM", ["hello", "missing"])
    assert 0 in hits and hits[0] == [0.1, 0.2]
    assert 1 not in hits


@pytest.mark.asyncio
async def test_observability_health_metrics_and_logging(test_client):
    client, _ = test_client

    live = await client.get("/health/live")
    assert live.status_code == 200
    assert live.json()["status"] == "alive"
    assert "X-Request-ID" in live.headers

    health = await client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "healthy"
    assert body["database"] == "connected"
    assert body["redis"] == "connected"
    assert "queue_backlog" in body

    metrics = await client.get("/metrics")
    assert metrics.status_code == 200
    assert "ios_http_requests_total" in metrics.text

    # Structured JSON log redaction
    tok_req = request_id_ctx.set("req-123")
    tok_org = org_id_ctx.set("org-456")
    try:
        formatter = JsonLogFormatter()
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Connecting to postgresql://admin:SuperSecret99@db:5432/app",
            args=(),
            exc_info=None,
        )
        formatted = json.loads(formatter.format(record))
        assert "SuperSecret99" not in formatted["message"]
        assert formatted["request_id"] == "req-123"
        assert formatted["org_id"] == "org-456"
    finally:
        request_id_ctx.reset(tok_req)
        org_id_ctx.reset(tok_org)


def test_alembic_0008_migration_contains_rls_and_indexes():
    from pathlib import Path

    mig_path = (
        Path(__file__).resolve().parent.parent
        / "alembic"
        / "versions"
        / "0008_enterprise_upgrade.py"
    )
    sql_src = mig_path.read_text(encoding="utf-8")
    assert "ENABLE ROW LEVEL SECURITY" in sql_src
    assert "FORCE ROW LEVEL SECURITY" in sql_src
    assert "app.current_org_id" in sql_src
    assert "organization_memberships" in sql_src
    assert "ef_construction = 64" in sql_src
