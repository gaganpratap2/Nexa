
import json

import pytest

from app.ml.datasets.versioning import (
    DatasetVersioningError,
    version_dataset,
)


def test_create_dataset_version(tmp_path):
    source = tmp_path / "customers.csv"
    storage = tmp_path / "storage"

    source.write_text(
        "age,income\n25,40000\n30,60000\n",
        encoding="utf-8",
    )

    version = version_dataset(
        source,
        storage,
        "customers",
    )

    assert version.dataset_name == "customers"
    assert len(version.version_id) == 64
    assert version.sha256 == version.version_id
    assert version.format == "csv"
    assert version.size_bytes > 0


def test_identical_content_returns_same_version(tmp_path):
    storage = tmp_path / "storage"

    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"

    content = "age,income\n25,40000\n"

    first.write_text(content, encoding="utf-8")
    second.write_text(content, encoding="utf-8")

    version_one = version_dataset(first, storage, "customers")
    version_two = version_dataset(second, storage, "customers")

    assert version_one.version_id == version_two.version_id
    assert version_one.file_path == version_two.file_path


def test_modified_content_creates_new_version(tmp_path):
    storage = tmp_path / "storage"

    source = tmp_path / "customers.csv"

    source.write_text("age\n25\n", encoding="utf-8")
    first = version_dataset(source, storage, "customers")

    source.write_text("age\n30\n", encoding="utf-8")
    second = version_dataset(source, storage, "customers")

    assert first.version_id != second.version_id


def test_stored_dataset_matches_source(tmp_path):
    source = tmp_path / "customers.csv"
    source.write_text("age\n25\n", encoding="utf-8")

    version = version_dataset(
        source,
        tmp_path / "storage",
        "customers",
    )

    assert open(version.file_path, encoding="utf-8").read() == (
        source.read_text(encoding="utf-8")
    )


def test_manifest_contains_version_metadata(tmp_path):
    source = tmp_path / "customers.csv"
    source.write_text("age\n25\n", encoding="utf-8")

    version = version_dataset(
        source,
        tmp_path / "storage",
        "customers",
    )

    with open(version.manifest_path, encoding="utf-8") as file:
        manifest = json.load(file)

    assert manifest["dataset_name"] == "customers"
    assert manifest["version_id"] == version.version_id
    assert manifest["sha256"] == version.sha256


def test_missing_source_rejected(tmp_path):
    with pytest.raises(DatasetVersioningError):
        version_dataset(
            tmp_path / "missing.csv",
            tmp_path / "storage",
            "customers",
        )


def test_unsupported_format_rejected(tmp_path):
    source = tmp_path / "customers.json"
    source.write_text("{}", encoding="utf-8")

    with pytest.raises(DatasetVersioningError):
        version_dataset(source, tmp_path / "storage", "customers")


@pytest.mark.parametrize(
    "name",
    ["../customers", "..", "customer/data", "", "customer name"],
)
def test_unsafe_dataset_names_rejected(tmp_path, name):
    source = tmp_path / "customers.csv"
    source.write_text("age\n25\n", encoding="utf-8")

    with pytest.raises(DatasetVersioningError):
        version_dataset(source, tmp_path / "storage", name)


def test_existing_version_content_tampering_is_detected(tmp_path):
    source = tmp_path / "customers.csv"
    source.write_text("age\n25\n", encoding="utf-8")

    storage = tmp_path / "storage"
    version = version_dataset(source, storage, "customers")

    with open(version.file_path, "w", encoding="utf-8") as file:
        file.write("tampered data")

    with pytest.raises(DatasetVersioningError):
        version_dataset(source, storage, "customers")


def test_source_file_is_not_modified(tmp_path):
    source = tmp_path / "customers.csv"
    original = "age\n25\n"
    source.write_text(original, encoding="utf-8")

    version_dataset(source, tmp_path / "storage", "customers")

    assert source.read_text(encoding="utf-8") == original
