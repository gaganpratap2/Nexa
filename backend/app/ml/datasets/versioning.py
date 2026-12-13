
import hashlib
import json
import os
import re
import shutil
import tempfile

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class DatasetVersioningError(Exception):
    """Raised when dataset versioning fails."""


@dataclass(frozen=True)
class DatasetVersion:
    dataset_name: str
    version_id: str
    file_path: str
    manifest_path: str
    sha256: str
    size_bytes: int
    format: str
    created_at: str


_DATASET_NAME_PATTERN = re.compile(
    r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$"
)


def _validate_dataset_name(dataset_name: str) -> None:
    if not _DATASET_NAME_PATTERN.fullmatch(dataset_name):
        raise DatasetVersioningError(
            "Dataset name must be 1-64 characters and contain "
            "only letters, numbers, underscores or hyphens."
        )


def _calculate_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):  #Reads the file in chunks of 1 MB.
            digest.update(chunk)

    return digest.hexdigest()


def _atomic_copy(source: Path, destination: Path) -> None:
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=".dataset-",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

        shutil.copyfile(source, temporary_path)
        os.replace(temporary_path, destination)

    except OSError as exc:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

        raise DatasetVersioningError(
            "Unable to store dataset version."
        ) from exc


def _write_manifest(
    manifest_path: Path,
    manifest: dict[str, Any],
) -> None:
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=manifest_path.parent,
            prefix=".manifest-",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(manifest, temporary_file, indent=2)
            temporary_file.write("\n")

        os.replace(temporary_path, manifest_path)

    except (OSError, TypeError, ValueError) as exc:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

        raise DatasetVersioningError(
            "Unable to write dataset manifest."
        ) from exc


def version_dataset(
    source_path: str | Path,
    storage_dir: str | Path,
    dataset_name: str,
) -> DatasetVersion:
    """
    Store a CSV dataset using its SHA-256 hash as the version ID.

    Repeated ingestion of identical content returns the same version.
    The original source file is never modified.
    """

    _validate_dataset_name(dataset_name)

    source = Path(source_path)

    if not source.exists() or not source.is_file():
        raise DatasetVersioningError(
            "Source dataset does not exist."
        )

    if source.suffix.lower() != ".csv":
        raise DatasetVersioningError(
            "Only CSV datasets are supported."
        )

    try:
        storage_root = Path(storage_dir).resolve()
        dataset_root = storage_root / dataset_name
        dataset_root.mkdir(parents=True, exist_ok=True)

        initial_hash = _calculate_sha256(source)
        size_bytes = source.stat().st_size

        version_id = initial_hash
        version_dir = dataset_root / "versions" / version_id
        version_dir.mkdir(parents=True, exist_ok=True)

        stored_file = version_dir / f"{dataset_name}.csv"
        manifest_path = version_dir / "manifest.json"

        if stored_file.exists():
            stored_hash = _calculate_sha256(stored_file)

            if stored_hash != initial_hash:
                raise DatasetVersioningError(
                    "Existing version content does not match its hash."
                )
        else:
            _atomic_copy(source, stored_file)

        # Detect source changes during ingestion.
        final_source_hash = _calculate_sha256(source)
        stored_hash = _calculate_sha256(stored_file)

        if final_source_hash != initial_hash or stored_hash != initial_hash:
            raise DatasetVersioningError(
                "Dataset changed while versioning was in progress."
            )

        if not manifest_path.exists():
            created_at = datetime.now(timezone.utc).isoformat()

            manifest = {
                "dataset_name": dataset_name,
                "version_id": version_id,
                "sha256": initial_hash,
                "size_bytes": size_bytes,
                "format": "csv",
                "created_at": created_at,
            }

            _write_manifest(manifest_path, manifest)

        else:
            with manifest_path.open("r", encoding="utf-8") as file:
                manifest = json.load(file)

            if (
                manifest.get("version_id") != version_id
                or manifest.get("sha256") != initial_hash
            ):
                raise DatasetVersioningError(
                    "Existing manifest does not match dataset content."
                )

            created_at = manifest["created_at"]

        return DatasetVersion(
            dataset_name=dataset_name,
            version_id=version_id,
            file_path=str(stored_file),
            manifest_path=str(manifest_path),
            sha256=initial_hash,
            size_bytes=size_bytes,
            format="csv",
            created_at=created_at,
        )

    except DatasetVersioningError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DatasetVersioningError(
            "Dataset versioning operation failed."
        ) from exc
