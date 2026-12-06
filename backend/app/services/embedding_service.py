import math
from typing import Any
from app.core.config import get_settings

class EmbeddingService:
    """
    Generates normalized text embeddings. The model is loaded lazily, when the first embedding request is made.
    """

    def __init__(
        self,
        model_name: str | None = None,
        expected_dimension: int | None = None,
        model: Any | None = None,
    ):
        setting = get_settings()

        self.model_name = (model_name or setting.EMBEDDING_MODEL_NAME )

        # self.expected_dimension = (expected_dimension or setting.EMBEDDING_DIMENSION)

        self.expected_dimension = ( expected_dimension if expected_dimension is not None else setting.EMBEDDING_DIMENSION )

        

        if self.expected_dimension <= 0:
            raise ValueError(
                "Embedding dimension must be greater than zero"
            )

        self._model = model


    def _load_model(self):
        """Load the embedding model only when needed."""

        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is not installed"
                ) from exc

            self._model = SentenceTransformer(
                self.model_name
            )
        return self._model


    def embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """ Convert multiple text inputs into normalized vectors. Returns one vector per input text. """

        if not texts: 
            return []

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):
            raise ValueError(
                "Every input text must be a non-empty string"
            )

        model = self._load_model()

        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        if len(vectors) != len(texts):
            raise RuntimeError(
                "Embedding model returned an incorrect number "
                "of vectors"
            )

        if hasattr(vectors, "tolist"):
            vectors = vectors.tolist()

        results = []

        for vector in vectors :
            if len(vector) != self.expected_dimension:
                raise RuntimeError(
                    "Embedding dimension mismatch: "
                    f"expected {self.expected_dimension}, "
                    f"received {len(vector)}"
                )

            converted_vector = []

            for value in vector:
                number = float(value)

                if not math.isfinite(number):
                    raise RuntimeError(
                        "Embedding contains a non-finite value"
                    )

                converted_vector.append(number)

            results.append(converted_vector)

        return results

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding for one text."""

        return self.embed_texts([text])[0]


