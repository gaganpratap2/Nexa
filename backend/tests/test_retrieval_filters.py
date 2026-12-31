
from unittest.mock import MagicMock

import pytest

from app.services.retrieval_filters import (
    apply_document_metadata_filters,
    build_metadata_filter_conditions,
    validate_metadata_filters,
)


def test_none_metadata_filters_returns_empty_mapping():
    assert validate_metadata_filters(None) == {}


def test_valid_metadata_filters_are_normalized():
    result = validate_metadata_filters(
        {
            " department ": " engineering ",
            "document_type": "technical",
        }
    )

    assert result == {
        "department": "engineering",
        "document_type": "technical",
    }


def test_empty_metadata_filters_are_allowed():
    assert validate_metadata_filters({}) == {}


@pytest.mark.parametrize(
    "value",
    [
        [],
        "engineering",
        123,
        True,
    ],
)
def test_rejects_non_mapping_metadata_filters(value):
    with pytest.raises(ValueError):
        validate_metadata_filters(value)


@pytest.mark.parametrize(
    "filters",
    [
        {"": "engineering"},
        {"department": ""},
        {"department": "   "},
        {"department": 123},
        {"department": True},
        {"department": None},
        {"_internal": "value"},
    ],
)
def test_rejects_invalid_metadata_filter_entries(filters):
    with pytest.raises(ValueError):
        validate_metadata_filters(filters)


def test_rejects_too_many_filters():
    filters = {
        f"field_{index}": f"value_{index}"
        for index in range(11)
    }

    with pytest.raises(ValueError, match="cannot contain more than"):
        validate_metadata_filters(filters)


def test_rejects_long_metadata_key():
    with pytest.raises(ValueError, match="key is too long"):
        validate_metadata_filters(
            {"a" * 101: "value"}
        )


def test_rejects_long_metadata_value():
    with pytest.raises(ValueError, match="value is too long"):
        validate_metadata_filters(
            {"department": "x" * 201}
        )


def test_rejects_duplicate_normalized_keys():
    with pytest.raises(ValueError, match="duplicate normalized"):
        validate_metadata_filters(
            {
                "department": "engineering",
                " department ": "finance",
            }
        )


def test_build_metadata_conditions_returns_one_condition_per_filter():
    conditions = build_metadata_filter_conditions(
        {
            "department": "engineering",
            "document_type": "technical",
        }
    )

    assert len(conditions) == 2


def test_build_metadata_conditions_returns_empty_list():
    assert build_metadata_filter_conditions(None) == []


def test_apply_metadata_filters_without_filters_returns_same_query():
    query = MagicMock()

    result = apply_document_metadata_filters(query, None)

    assert result is query
    query.filter.assert_not_called()


def test_apply_metadata_filters_applies_conditions():
    query = MagicMock()

    result = apply_document_metadata_filters(
        query,
        {"department": "engineering"},
    )

    query.filter.assert_called_once()

    assert result is query.filter.return_value
