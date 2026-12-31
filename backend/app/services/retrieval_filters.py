
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from sqlalchemy import and_

from app.models.document import Document


MAX_METADATA_FILTERS = 10   #Maximum number of metadata conditions  
MAX_METADATA_KEY_LENGTH = 100
MAX_METADATA_VALUE_LENGTH = 200


def validate_metadata_filters(
    metadata_filters: Mapping[str, Any] | None,
) -> dict[str, str]:
    """
    Validate exact-match filters for top-level document metadata.

    Only string keys and string values are supported in this version.
    """
    if metadata_filters is None:
        return {}

    if not isinstance(metadata_filters, Mapping):
        raise ValueError("metadata_filters must be a mapping or None")

    if len(metadata_filters) > MAX_METADATA_FILTERS:
        raise ValueError(
            f"metadata_filters cannot contain more than "
            f"{MAX_METADATA_FILTERS} entries"
        )

    validated: dict[str, str] = {}

    for key, value in metadata_filters.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("metadata filter keys must be non-empty strings")

        normalized_key = key.strip()

        if len(normalized_key) > MAX_METADATA_KEY_LENGTH:
            raise ValueError("metadata filter key is too long")

        if normalized_key.startswith("_"):
            raise ValueError("metadata filter keys cannot start with '_'")

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"metadata filter value for '{normalized_key}' "
                "must be a non-empty string"
            )

        normalized_value = value.strip()

        if len(normalized_value) > MAX_METADATA_VALUE_LENGTH:
            raise ValueError(
                f"metadata filter value is too long for '{key}'"
            )

        if normalized_key in validated:
            raise ValueError("duplicate normalized metadata filter key")

        validated[normalized_key] = normalized_value

    return validated


def build_metadata_filter_conditions(
    metadata_filters: Mapping[str, Any] | None,
) -> list:
    """
    Build parameterized SQLAlchemy conditions for document metadata.

    PostgreSQL JSON ->> extraction is used through SQLAlchemy's
    JSON expression API. User-provided values remain bound parameters.
    """
    filters = validate_metadata_filters(metadata_filters)

    return [
        Document.metadata_json[key].as_string() == value
        for key, value in filters.items()
    ]


def apply_document_metadata_filters(
    query,
    metadata_filters: Mapping[str, Any] | None,
):
    """
    Apply validated metadata conditions to an existing SQLAlchemy query.
    """
    conditions = build_metadata_filter_conditions(metadata_filters)

    if not conditions:
        return query

    return query.filter(and_(*conditions))
