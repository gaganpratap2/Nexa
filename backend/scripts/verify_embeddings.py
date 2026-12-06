import math
from app.services.embedding_service import EmbeddingService


def main():
    service = EmbeddingService()

    texts = [
        "Artificial intelligence helps computers learn from data.",
        "Machine learning is a branch of artificial intelligence.",
    ]

    embeddings = service.embed_texts(texts)

    assert len(embeddings) == 2

    for index, vector in enumerate(embeddings, start=1):
        assert len(vector) == 384
        assert all(math.isfinite(value) for value in vector)

        norm = math.sqrt(sum(value * value for value in vector))
        assert math.isclose(norm, 1.0, rel_tol=1e-4)

        print(
            f"Embedding {index}: "
            f"dimensions={len(vector)}, "
            f"normalized={math.isclose(norm, 1.0, rel_tol=1e-4)}"
        )

    print("\nReal embedding model verification successful.")


if __name__ == "__main__":
    main()