
import math

import pytest

from app.services.embedding_service import EmbeddingService


class FakeEmbeddingModel:
    def __init__(self, vectors):
        self.vectors = vectors
        self.received_texts = None
        self.received_options = None

    def encode(self, texts, **kwargs):
        self.received_texts = texts
        self.received_options = kwargs
        return self.vectors


def make_vectors(count=1, dimension=384):
    return [
        [0.1] * dimension
        for _ in range(count)
    ]


def test_generate_single_embedding():
    model = FakeEmbeddingModel(make_vectors())

    service = EmbeddingService(
        expected_dimension=384,
        model=model,
    )

    result = service.embed_text("What is machine learning?")

    assert len(result) == 384
    assert all(isinstance(value, float) for value in result)


def test_generate_multiple_embeddings():
    model = FakeEmbeddingModel(make_vectors(count=3))

    service = EmbeddingService(
        expected_dimension=384,
        model=model,
    )

    result = service.embed_texts([
        "Machine learning",
        "Deep learning",
        "Artificial intelligence",
    ])

    assert len(result) == 3
    assert all(len(vector) == 384 for vector in result)


def test_model_receives_normalization_option():
    model = FakeEmbeddingModel(make_vectors())

    service = EmbeddingService(
        model=model,
    )

    service.embed_text("NEXA")

    assert model.received_options["normalize_embeddings"] is True
    assert model.received_options["convert_to_numpy"] is True


def test_empty_input_returns_empty_list():
    service = EmbeddingService()

    result = service.embed_texts([])

    assert result == []
    assert service._model is None


@pytest.mark.parametrize(
    "texts",
    [
        [""],
        ["   "],
        ["valid text", ""],
        [None],
    ],
)
def test_invalid_text_is_rejected(texts):
    service = EmbeddingService(
        model=FakeEmbeddingModel(make_vectors())
    )

    with pytest.raises(ValueError):
        service.embed_texts(texts)


def test_dimension_mismatch_is_rejected():
    model = FakeEmbeddingModel(
        make_vectors(dimension=100)
    )

    service = EmbeddingService(
        expected_dimension=384,
        model=model,
    )

    with pytest.raises(
        RuntimeError,
        match="Embedding dimension mismatch",
    ):
        service.embed_text("NEXA")


def test_incorrect_vector_count_is_rejected():
    model = FakeEmbeddingModel(
        make_vectors(count=1)
    )

    service = EmbeddingService(
        expected_dimension=384,
        model=model,
    )

    with pytest.raises(
        RuntimeError,
        match="incorrect number of vectors",
    ):
        service.embed_texts([
            "First text",
            "Second text",
        ])


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_embedding_values_are_rejected(
    invalid_value,
):
    vector = make_vectors()
    vector[0][0] = invalid_value

    model = FakeEmbeddingModel(vector)

    service = EmbeddingService(
        expected_dimension=384,
        model=model,
    )

    with pytest.raises(
        RuntimeError,
        match="non-finite",
    ):
        service.embed_text("NEXA")


def test_embedding_dimension_must_be_positive():
    with pytest.raises(ValueError):
        EmbeddingService(
            expected_dimension=0,
        )


def test_embed_text_returns_one_vector():
    model = FakeEmbeddingModel(make_vectors())

    service = EmbeddingService(
        expected_dimension=384,
        model=model,
    )

    result = service.embed_text("NEXA platform")

    assert isinstance(result, list)
    assert len(result) == 384


def test_model_is_reused():
    model = FakeEmbeddingModel(make_vectors())

    service = EmbeddingService(
        expected_dimension=384,
        model=model,
    )

    service.embed_text("First request")
    first_model = service._model

    service.embed_text("Second request")

    assert service._model is first_model
