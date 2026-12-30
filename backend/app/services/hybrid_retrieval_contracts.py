
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal
from uuid import UUID


RetrievalSource = Literal["dense", "sparse", "both"]


@dataclass(frozen=True)
class HybridSearchCandidate:
    """
    A unique document chunk returned by dense, sparse, or both retrievers.

    Dense and sparse scores remain separate because they use different
    scoring systems and must not be directly compared.
    """

    document_id: UUID
    filename: str
    chunk_index: int
    content: str
    page_number: int | None

    dense_rank: int | None = None
    dense_score: float | None = None

    sparse_rank: int | None = None
    sparse_score: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, UUID):
            raise ValueError("document_id must be a UUID")

        if not isinstance(self.filename, str) or not self.filename.strip():
            raise ValueError("filename must be a non-empty string")

        if (
            isinstance(self.chunk_index, bool)
            or not isinstance(self.chunk_index, int)
            or self.chunk_index < 0
        ):
            raise ValueError("chunk_index must be a non-negative integer")

        if not isinstance(self.content, str):
            raise ValueError("content must be a string")

        if self.page_number is not None:
            if (
                isinstance(self.page_number, bool)
                or not isinstance(self.page_number, int)
                or self.page_number < 1
            ):
                raise ValueError("page_number must be a positive integer or None")

        self._validate_rank("dense_rank", self.dense_rank)
        self._validate_rank("sparse_rank", self.sparse_rank)

        self._validate_score("dense_score", self.dense_score)
        self._validate_score("sparse_score", self.sparse_score)

        if (self.dense_rank is None) != (self.dense_score is None):
            raise ValueError(
                "dense_rank and dense_score must either both be set or both be None"
            )

        if (self.sparse_rank is None) != (self.sparse_score is None):
            raise ValueError(
                "sparse_rank and sparse_score must either both be set or both be None"
            )

        if self.dense_rank is None and self.sparse_rank is None:
            raise ValueError(
                "candidate must originate from dense or sparse retrieval"
            )

        if self.dense_score is not None and not -1.0 <= self.dense_score <= 1.0:
            raise ValueError("dense_score must be between -1 and 1")

        if self.sparse_score is not None and self.sparse_score < 0:
            raise ValueError("sparse_score must be non-negative")

    @staticmethod
    def _validate_rank(name: str, value: int | None) -> None:
        if value is None:
            return

        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer or None")

    @staticmethod
    def _validate_score(name: str, value: float | None) -> None:
        if value is None:
            return

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be numeric or None")

        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")

    @property
    def retrieval_source(self) -> RetrievalSource:
        if self.dense_rank is not None and self.sparse_rank is not None:
            return "both"

        if self.dense_rank is not None:
            return "dense"

        return "sparse"


@dataclass(frozen=True)
class HybridRetrievalResult:
    """
    Candidate collection before score fusion or reranking.
    dense_count and sparse_count represent the number of results returned by each retriever before duplicate chunks are merged.
    """

    candidates: tuple[HybridSearchCandidate, ...]  #Unique candidate chunks collected from both retrievers.
    dense_count: int  #Number of results returned by dense retrieval before deduplication.
    sparse_count: int #Number of results returned by sparse retrieval before deduplication.

    def __post_init__(self) -> None:
        if not isinstance(self.candidates, tuple):
            raise ValueError("candidates must be a tuple")

        if any(
            not isinstance(candidate, HybridSearchCandidate)
            for candidate in self.candidates
        ):
            raise ValueError("all candidates must be HybridSearchCandidate instances")

        for name, value in (
            ("dense_count", self.dense_count),
            ("sparse_count", self.sparse_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

        identities = [
            (candidate.document_id, candidate.chunk_index)
            for candidate in self.candidates
        ]

        if len(identities) != len(set(identities)):
            raise ValueError("candidate chunks must be unique")

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)
