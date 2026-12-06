"""
Unit and integration tests for Stage-1 keyword scoring and hybrid retrieval.
Verifies stopword filtering, 4-character prefix fallback, empty/stopword-only queries,
non-inflation of irrelevant documents, and regression-free hybrid search ranking.
"""

import uuid
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.core.database import Base
from app.models.document import Document, DocumentChunk, DocumentStatus
from app.models.organization import Organization
from app.services.embedding_service import embedding_service, generate_deterministic_mock_embedding
from app.services.reranker_service import STOPWORDS as RERANKER_STOPWORDS
from app.services.retrieval_service import (
    STOPWORDS,
    RetrievalService,
    compute_keyword_score,
)


def test_stopwords_shared_without_circular_import():
    assert STOPWORDS is RERANKER_STOPWORDS
    assert {"the", "and", "are", "without", "with", "for", "what", "how"}.issubset(STOPWORDS)


def test_exact_keyword_matching_preserved():
    content = "The Arc Reactor utilizes palladium core containment. Cold fusion sustains the core."
    # 'the' is ignored; 'palladium' (1x = 2.0) + 'core' (2x = 4.0)
    score = compute_keyword_score(content, "the palladium core")
    assert score == 6.0


def test_stopword_filtering_blocks_inflation_and_substring_noise():
    # Previously 'the' (2x=4.0), 'without' (2.0), and substring 'are'/'and' inflated scores.
    irrelevant = "The hardware command module monitors the backup cells without standby relays."
    assert compute_keyword_score(irrelevant, "what are the and without") == 0.0
    # Meaningful query term 'plasma' should not match unrelated short words via 'the'/'are'/'and'/'without'
    relevant_score = compute_keyword_score("Plasma flux density reaches peak output.", "what are the plasma dynamics without")
    irrelevant_score = compute_keyword_score(irrelevant, "what are the plasma dynamics without")
    assert relevant_score == 2.0
    assert irrelevant_score == 0.0


def test_prefix_fallback_nanostructure_and_coordinate():
    assert compute_keyword_score("Gold-titanium nanoparticle matrix.", "nanostructure") == 0.5
    assert compute_keyword_score("Decentralized algorithms ensure coordinated swarm tactics.", "coordinate") == 0.5


def test_prefix_fallback_respects_min_length_and_avoids_arbitrary_substrings():
    # Tokens shorter than 5 chars must not trigger prefix fallback
    assert compute_keyword_score("A small card sits on the desk.", "cart") == 0.0
    assert compute_keyword_score("Several cats slept quietly.", "category") == 0.0
    # Short meaningful token ('ion', 3 chars) must not match inside 'fusion' or 'propulsion'
    assert compute_keyword_score("Cold fusion propulsion dynamics.", "ion") == 0.0
    # Prefix must match at word start, not mid-word substring
    assert compute_keyword_score("Submarine navigation systems.", "marine") == 0.0


def test_stopword_only_and_empty_queries_safe():
    sample = "The quick brown fox jumps over the lazy dog."
    assert compute_keyword_score(sample, "what are the and is for with") == 0.0
    assert compute_keyword_score(sample, "") == 0.0
    assert compute_keyword_score("", "palladium fusion") == 0.0
    assert compute_keyword_score("the and of", "the and of") == 0.0


@pytest_asyncio.fixture
async def seeded_retrieval_session(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "mock")
    monkeypatch.setattr(
        embedding_service,
        "generate_embedding",
        lambda text: _async_return(generate_deterministic_mock_embedding(text)),
    )

    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as session:
        org = Organization(id=uuid.uuid4(), name="Stark Industries", slug="stark-industries")
        session.add(org)
        await session.flush()

        fixtures = [
            ("arc_reactor_tech.pdf", 1, "# ARC REACTOR FUSION SPECIFICATION",
             "The Arc Reactor utilizes palladium core containment to catalyze cold fusion reactions. "
             "Plasma flux density reaches peak power output with minimal thermal dissipation. "
             "The magnetic field coils maintain toroidal plasma equilibrium at 45 Tesla."),
            ("iron_legion_avionics.pdf", 1, "# IRON LEGION AVIONICS AND SENSOR NETWORKS",
             "Autonomous drone avionics employ neural mesh navigation and localized sensor networks. "
             "Decentralized flight algorithms ensure coordinated swarm tactics and perimeter defense. "
             "Lidar telemetry operates at 905 nanometers with millimeter precision mapping."),
            ("iron_legion_avionics.pdf", 2, "# SWARM FLIGHT FORMATION AND COMBAT PROTOCOLS",
             "Swarm formation Bravo synchronizes velocity vectors across all operational sentry units. "
             "If the command drone signal degrades below 40 dBm, sub-units revert to autonomous waypoint patrolling. "
             "Encrypted laser frequency hop links prevent hostile electronic warfare jamming."),
            ("iron_legion_avionics.pdf", 3, "# PROPULSION AND REPULSOR VECTORING",
             "Micro-thruster repulsor assemblies provide 360-degree attitude control in supersonic sub-orbital flight. "
             "Solid-state ion turbines deliver sustained atmospheric loiter time of up to 48 hours without refueling. "
             "High-g dampening inertial compensators protect avionics hardware during rapid evasion maneuvers."),
            ("mark_lxxxv_armor_specs.pdf", 1, "# NANOTECHNOLOGY COMPOSITE MATRIX",
             "The Mark LXXXV armor features a reconfigurable gold-titanium nanoparticle matrix. "
             "Nanite injectors synthesize physical shields and energy blades on demand. "
             "Sub-dermal shock absorption layers dissipate up to 85 gigajoules of kinetic impact force."),
            ("mark_lxxxv_armor_specs.pdf", 2, "# WEAPONS AND INTEGRATED POWER ROUTING",
             "Integrated repulsor beam emitters draw directly from the chest-mounted RT-unit. "
             "The lightning refocuser dorsal apparatus concentrates external electrical energy into amplified repulsor discharge. "
             "Vibranium-reinforced gauntlets withstand extreme mechanical stress during heavy orbital re-entry."),
        ]

        docs = {}
        for title, page, heading, content in fixtures:
            if title not in docs:
                doc = Document(
                    id=uuid.uuid4(),
                    org_id=org.id,
                    title=title,
                    file_path=f"/eval/fixtures/{title}",
                    file_size_bytes=1024,
                    status=DocumentStatus.COMPLETED,
                )
                session.add(doc)
                await session.flush()
                docs[title] = doc

            chunk = DocumentChunk(
                id=uuid.uuid4(),
                document_id=docs[title].id,
                org_id=org.id,
                chunk_index=page - 1,
                content=content,
                page_number=page,
                section_heading=heading,
                embedding=generate_deterministic_mock_embedding(content),
            )
            session.add(chunk)

        await session.commit()
        yield session, org.id

    await engine.dispose()


async def _async_return(value):
    return value


@pytest.mark.asyncio
async def test_hybrid_search_irrelevant_docs_not_inflated_and_regressions_fixed(seeded_retrieval_session):
    session, org_id = seeded_retrieval_session
    service = RetrievalService()

    # tc-033: semantic paraphrase should rank iron_legion_avionics.pdf p1 at top
    res_33 = await service.hybrid_search(
        db=session,
        org_id=org_id,
        query="How does the unmanned aerial fleet coordinate aerial group positioning without colliding?",
        top_k=5,
        use_cache=False,
    )
    assert len(res_33) == 5
    assert res_33[0].document_title == "iron_legion_avionics.pdf"
    assert res_33[0].page_number == 1

    # tc-030: multi-document query should retrieve both arc_reactor_tech.pdf p1 and iron_legion_avionics.pdf p3 in top 5
    res_30 = await service.hybrid_search(
        db=session,
        org_id=org_id,
        query="What propulsion mechanisms are shared between the Iron Legion loiter units and Arc Reactor fusion dynamics?",
        top_k=5,
        use_cache=False,
    )
    top5_pairs = {(r.document_title, r.page_number) for r in res_30}
    assert ("arc_reactor_tech.pdf", 1) in top5_pairs
    assert ("iron_legion_avionics.pdf", 3) in top5_pairs

    # tc-035: prefix fallback preserves nanoparticle retrieval without stopword noise
    res_35 = await service.hybrid_search(
        db=session,
        org_id=org_id,
        query="What flexible nanostructure enables Tony to reshape offensive and defensive weapons instantaneously?",
        top_k=5,
        use_cache=False,
    )
    top5_35 = {(r.document_title, r.page_number) for r in res_35}
    assert ("mark_lxxxv_armor_specs.pdf", 1) in top5_35
