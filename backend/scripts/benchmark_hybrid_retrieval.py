
from __future__ import annotations

import random
import statistics
import time
from uuid import uuid4

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session


from app.services.retrieval_service import semantic_search
from app.services.sparse_retrieval_service import sparse_search
from app.services.hybrid_retrieval_service import hybrid_search
from app.services.rrf_service import reciprocal_rank_fusion


DATABASE_NAME = "nexa_test_db"
CHUNK_COUNT = 10_000
BATCH_SIZE = 500
TOP_K = 10
QUERY = "authentication access tokens"

ORG_ID = uuid4()
USER_ID = uuid4()


class BenchmarkEmbeddingService:
    """Deterministic 384-dimensional query embedding."""

    def embed_text(self, value: str) -> list[float]:
        if value.strip() != QUERY:
            raise ValueError("Unexpected benchmark query")

        return [1.0] + [0.0] * 383


def vector_string(values: list[float]) -> str:
    return "[" + ",".join(f"{value:.8f}" for value in values) + "]"


def create_temp_tables(connection) -> None:
    connection.execute(text("""
        CREATE TEMP TABLE documents (
            id UUID PRIMARY KEY,
            organization_id UUID NOT NULL,
            uploaded_by UUID NOT NULL,
            filename VARCHAR(255) NOT NULL,
            storage_key VARCHAR(500) NOT NULL,
            content_type VARCHAR(100) NOT NULL,
            file_size BIGINT NOT NULL,
            status VARCHAR(30) NOT NULL,
            processing_started_at TIMESTAMPTZ,
            metadata_json JSON NOT NULL DEFAULT '{}',
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """))

    connection.execute(text("""
        CREATE TEMP TABLE document_chunks (
            id UUID PRIMARY KEY,
            document_id UUID NOT NULL,
            organization_id UUID NOT NULL,
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            embedding VECTOR(384),
            page_number INTEGER,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE(document_id, chunk_index)
        )
    """))


def insert_synthetic_data(connection) -> None:
    rng = random.Random(20270102)

    document_ids = [uuid4() for _ in range(100)]

    documents = [
        {
            "id": document_id,
            "organization_id": ORG_ID,
            "uploaded_by": USER_ID,
            "filename": f"benchmark-{index}.pdf",
            "storage_key": f"benchmark/{uuid4().hex}.pdf",
            "content_type": "application/pdf",
            "file_size": 1000,
            "status": "completed",
        }
        for index, document_id in enumerate(document_ids)
    ]

    connection.execute(
        text("""
            INSERT INTO documents (
                id, organization_id, uploaded_by, filename,
                storage_key, content_type, file_size, status
            )
            VALUES (
                :id, :organization_id, :uploaded_by, :filename,
                :storage_key, :content_type, :file_size, :status
            )
        """),
        documents,
    )

    chunks = []

    for index in range(CHUNK_COUNT):
        document_index = index // 100
        chunk_index = index % 100

        # Ten percent contain the lexical query terms.
        if index % 10 == 0:
            content = (
                f"Authentication access tokens security "
                f"authorization document section {index}."
            )
        else:
            content = (
                f"Database storage indexing transaction "
                f"architecture section {index}."
            )

        # Most vectors are random. A small subset is deliberately
        # close to the query vector to create meaningful dense matches.
        values = [rng.gauss(0.0, 0.05) for _ in range(384)]

        if index % 10 == 0:
            values[0] += 1.0

        norm = sum(value * value for value in values) ** 0.5
        values = [value / norm for value in values]

        chunks.append({
            "id": uuid4(),
            "document_id": document_ids[document_index],
            "organization_id": ORG_ID,
            "chunk_index": chunk_index,
            "content": content,
            "embedding": vector_string(values),
            "page_number": chunk_index + 1,
        })

        if len(chunks) >= BATCH_SIZE:
            connection.execute(
                text("""
                    INSERT INTO document_chunks (
                        id, document_id, organization_id,
                        chunk_index, content, embedding, page_number
                    )
                    VALUES (
                        :id, :document_id, :organization_id,
                        :chunk_index, :content,
                        CAST(:embedding AS vector(384)), :page_number
                    )
                """),
                chunks,
            )
            chunks.clear()

    if chunks:
        connection.execute(
            text("""
                INSERT INTO document_chunks (
                    id, document_id, organization_id,
                    chunk_index, content, embedding, page_number
                )
                VALUES (
                    :id, :document_id, :organization_id,
                    :chunk_index, :content,
                    CAST(:embedding AS vector(384)), :page_number
                )
            """),
            chunks,
        )


def create_indexes(connection) -> None:
    connection.execute(text("""
        CREATE INDEX benchmark_chunks_hnsw
        ON document_chunks
        USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 64)
        WHERE embedding IS NOT NULL
    """))

    connection.execute(text("""
        CREATE INDEX benchmark_chunks_fts
        ON document_chunks
        USING gin (to_tsvector('english', content))
    """))

    connection.execute(text("""
        CREATE INDEX benchmark_chunks_org
        ON document_chunks (organization_id)
    """))

    connection.execute(text("""
        CREATE INDEX benchmark_documents_org
        ON documents (organization_id)
    """))

    connection.execute(text("ANALYZE documents"))
    connection.execute(text("ANALYZE document_chunks"))


def explain_queries(connection) -> None:
    query_vector = vector_string([1.0] + [0.0] * 383)

    dense_plan = connection.execute(
        text("""
            EXPLAIN (ANALYZE, BUFFERS)
            SELECT dc.id
            FROM document_chunks dc
            JOIN documents d
              ON d.id = dc.document_id
             AND d.organization_id = dc.organization_id
            WHERE dc.organization_id = :org_id
              AND d.organization_id = :org_id
              AND d.status = 'completed'
              AND dc.embedding IS NOT NULL
            ORDER BY dc.embedding <=> CAST(:query_vector AS vector(384))
            LIMIT 10
        """),
        {"org_id": ORG_ID, "query_vector": query_vector},
    ).scalars().all()

    sparse_plan = connection.execute(
        text("""
            EXPLAIN (ANALYZE, BUFFERS)
            SELECT dc.id
            FROM document_chunks dc
            JOIN documents d
              ON d.id = dc.document_id
             AND d.organization_id = dc.organization_id
            WHERE dc.organization_id = :org_id
              AND d.organization_id = :org_id
              AND d.status = 'completed'
              AND dc.embedding IS NOT NULL
              AND to_tsvector('english', dc.content)
                  @@ websearch_to_tsquery('english', :query)
            ORDER BY ts_rank_cd(
                to_tsvector('english', dc.content),
                websearch_to_tsquery('english', :query)
            ) DESC
            LIMIT 10
        """),
        {"org_id": ORG_ID, "query": QUERY},
    ).scalars().all()


    connection.execute(text("SET LOCAL enable_indexscan = off"))

    try:
        exact_plan = connection.execute(
            text("""
                EXPLAIN (ANALYZE, BUFFERS)
                SELECT dc.document_id, dc.chunk_index
                FROM document_chunks dc
                JOIN documents d
                  ON d.id = dc.document_id
                 AND d.organization_id = dc.organization_id
                WHERE dc.organization_id = :org_id
                  AND d.organization_id = :org_id
                  AND d.status = 'completed'
                  AND dc.embedding IS NOT NULL
                ORDER BY
                    dc.embedding <=> CAST(:query_vector AS vector(384)),
                    dc.id
                LIMIT 10
            """),
            {
                "org_id": ORG_ID,
                "query_vector": query_vector,
            },
        ).scalars().all()

    finally:
        connection.execute(text("SET LOCAL enable_indexscan = on"))

    print("\nEXACT VECTOR QUERY PLAN")
    print("\n".join(exact_plan))


    print("\nDENSE QUERY PLAN")
    print("\n".join(dense_plan))

    print("\nSPARSE QUERY PLAN")
    print("\n".join(sparse_plan))


def exact_vector_search(connection) -> set[tuple]:
    """
    Calculate exact nearest neighbors by disabling index scans locally.

    This is the ground-truth result set for HNSW recall@10.
    The setting applies only inside the current transaction.
    """
    query_vector = vector_string([1.0] + [0.0] * 383)

    connection.execute(text("SET LOCAL enable_indexscan = off"))

    try:
        rows = connection.execute(
            text("""
                SELECT dc.document_id, dc.chunk_index
                FROM document_chunks dc
                JOIN documents d
                  ON d.id = dc.document_id
                 AND d.organization_id = dc.organization_id
                WHERE dc.organization_id = :org_id
                  AND d.organization_id = :org_id
                  AND d.status = 'completed'
                  AND dc.embedding IS NOT NULL
                ORDER BY
                    dc.embedding <=> CAST(:query_vector AS vector(384)),
                    dc.id
                LIMIT :top_k
            """),
            {
                "org_id": ORG_ID,
                "query_vector": query_vector,
                "top_k": TOP_K,
            },
        ).all()

    finally:
        connection.execute(text("SET LOCAL enable_indexscan = on"))

    return {
        (row.document_id, row.chunk_index)
        for row in rows
    }




def measure_search(session, search_function, **kwargs):
    timings = []
    results = None

    # Warm-up execution.
    search_function(**kwargs)

    for _ in range(7):
        start = time.perf_counter()
        results = search_function(**kwargs)
        timings.append((time.perf_counter() - start) * 1000)

    return results, statistics.median(timings)


def main() -> None:
    from dotenv import load_dotenv
    import os

    load_dotenv(".env")

    database_url = os.environ.get("NEXA_TEST_DATABASE_URL")

    if not database_url:
        raise RuntimeError("NEXA_TEST_DATABASE_URL is missing")

    engine = create_engine(database_url, pool_pre_ping=True)

    try:
        with engine.connect() as connection:
            actual_database = connection.execute(
                text("SELECT current_database()")
            ).scalar_one()

            if actual_database != DATABASE_NAME:
                raise RuntimeError(
                    f"Safety check failed: connected to {actual_database}"
                )

            transaction = connection.get_transaction()

            if transaction is None:
                raise RuntimeError("Expected an active SQLAlchemy transaction")

            try:
                print("Creating isolated temporary tables...")
                create_temp_tables(connection)

                print(f"Inserting {CHUNK_COUNT:,} synthetic chunks...")
                insert_synthetic_data(connection)

                print("Building temporary retrieval indexes...")
                create_indexes(connection)

                with Session(bind=connection) as session:
                    common = {
                        "db": session,
                        "organization_id": ORG_ID,
                        "query": QUERY,
                        "top_k": TOP_K,
                    }

                    dense_results, dense_ms = measure_search(
                        session,
                        semantic_search,
                        **common,
                        embedding_service=BenchmarkEmbeddingService(),
                    )

                    sparse_results, sparse_ms = measure_search(
                        session,
                        sparse_search,
                        **common,
                    )   

                    dense_ids = {
                        (item.document_id, item.chunk_index)
                        for item in dense_results
                    }
                    
                    sparse_ids = {
                        (item.document_id, item.chunk_index)
                       for item in sparse_results
                    }

                    hybrid_kwargs = {
                        "db": session,
                        "organization_id": ORG_ID,
                        "query": QUERY,
                        "dense_top_k": TOP_K,
                        "sparse_top_k": TOP_K,
                        "embedding_service": BenchmarkEmbeddingService(),
                    }

                    # Warm-up
                    hybrid_and_fuse(**hybrid_kwargs)

                    hybrid_timings = []
                    rrf_timings = []
                    end_to_end_timings = []

                    hybrid_result = None
                    fused_results = None

                    for _ in range(7):
                        start = time.perf_counter()

                        current_hybrid = hybrid_search(**hybrid_kwargs)

                        hybrid_timings.append(
                            (time.perf_counter() - start) * 1000
                        )

                        start = time.perf_counter()

                        current_fused = reciprocal_rank_fusion(
                            retrieval_result=current_hybrid,
                            k=60,
                            dense_weight=1.0,
                            sparse_weight=1.0,
                        )

                        rrf_timings.append(
                            (time.perf_counter() - start) * 1000
                        )

                        end_to_end_timings.append(
                            hybrid_timings[-1] + rrf_timings[-1]
                        )

                        hybrid_result = current_hybrid
                        fused_results = current_fused

                    hybrid_ms = statistics.median(hybrid_timings)
                    rrf_ms = statistics.median(rrf_timings)
                    end_to_end_ms = statistics.median(end_to_end_timings)

                    exact_ids = exact_vector_search(connection)

                    hnsw_recall = (
                        len(dense_ids.intersection(exact_ids))
                        / len(exact_ids)
                        if exact_ids
                        else 0.0
                    )

                    fused_top_10 = fused_results[:TOP_K]

                    def is_relevant(content: str) -> bool:
                        normalized = content.lower()
                        return all(
                            term in normalized
                            for term in (
                                "authentication",
                                "access",
                                "tokens",
                            )
                        )

                    hybrid_precision = (
                        sum(
                            is_relevant(item.candidate.content)
                            for item in fused_top_10
                        )
                        / len(fused_top_10)
                        if fused_top_10
                        else 0.0
                    )

                    both_count = sum(
                        candidate.retrieval_source == "both"
                        for candidate in hybrid_result.candidates
                    )

                    dense_only_count = sum(
                        candidate.retrieval_source == "dense"
                        for candidate in hybrid_result.candidates
                    )

                    sparse_only_count = sum(
                        candidate.retrieval_source == "sparse"
                        for candidate in hybrid_result.candidates
                    )

                    print("\nHYBRID + RRF BENCHMARK")
                    print(f"Hybrid median latency: {hybrid_ms:.2f} ms")
                    print(f"RRF median latency: {rrf_ms:.4f} ms")
                    print(
                        f"End-to-end median latency: "
                        f"{end_to_end_ms:.2f} ms"
                    )

                    print(
                        f"Hybrid unique candidates: "
                        f"{hybrid_result.candidate_count}"
                    )

                    print(f"Dense candidates: {hybrid_result.dense_count}")
                    print(f"Sparse candidates: {hybrid_result.sparse_count}")
                    print(f"Candidates from both: {both_count}")
                    print(f"Dense-only candidates: {dense_only_count}")
                    print(f"Sparse-only candidates: {sparse_only_count}")

                    print(
                        f"Hybrid RRF precision@{TOP_K}: "
                        f"{hybrid_precision:.2%}"
                    )

                    print(
                        f"HNSW recall@{TOP_K} against exact search: "
                        f"{hnsw_recall:.2%}"
                    )

                    print("\nBENCHMARK RESULTS")
                    print(f"Database: {actual_database}")
                    print(f"Synthetic chunks: {CHUNK_COUNT:,}")
                    print(f"Dense median latency: {dense_ms:.2f} ms")
                    print(f"Sparse median latency: {sparse_ms:.2f} ms")
                    print(f"Dense results: {len(dense_results)}")
                    print(f"Sparse results: {len(sparse_results)}")

                    # dense_ids = {
                    #     (item.document_id, item.chunk_index)
                    #     for item in dense_results
                    # }
                    # sparse_ids = {
                    #     (item.document_id, item.chunk_index)
                    #     for item in sparse_results
                    # }

                    overlap = dense_ids.intersection(sparse_ids)

                    print(
                        "Dense/sparse result overlap:",
                        f"{len(overlap)}/{TOP_K}",
                    )


                    def is_relevant(content: str) -> bool:
                        normalized = content.lower()
                        return all(
                            term in normalized
                            for term in ("authentication", "access", "tokens")
                        )


                    dense_relevant = sum(
                        is_relevant(item.content)
                        for item in dense_results
                    )

                    sparse_relevant = sum(
                        is_relevant(item.content)
                        for item in sparse_results
                    )

                    print(
                        f"Dense relevant@{TOP_K}: "
                        f"{dense_relevant}/{TOP_K}"
                    )

                    print(
                        f"Sparse relevant@{TOP_K}: "
                        f"{sparse_relevant}/{TOP_K}"
                    )

                explain_queries(connection)

            finally:
                # Temporary tables and their indexes are removed.
                transaction.rollback()
                print("\nTransaction rolled back. Benchmark data removed.")

    finally:
        engine.dispose()


def hybrid_and_fuse(**kwargs):
    hybrid_result = hybrid_search(**kwargs)

    fused_results = reciprocal_rank_fusion(
        retrieval_result=hybrid_result,
        k=60,
        dense_weight=1.0,
        sparse_weight=1.0,
    )

    return hybrid_result, fused_results


if __name__ == "__main__":
    main()
