
from pathlib import Path
from uuid import uuid4

from app.core.config import get_settings
from app.core.database import SessionLocal
from app.models import User, Organization, Document, DocumentChunk
from app.tasks.document_tasks import process_document_task


def main():
    settings = get_settings()
    storage_dir = Path(settings.DOCUMENT_STORAGE_DIR)
    storage_dir.mkdir(parents=True, exist_ok=True)

    unique_id = uuid4().hex
    storage_key = f"celery-test-{unique_id}.csv"
    file_path = storage_dir / storage_key

    user_id = None
    organization_id = None
    document_id = None
    task_result = None

    db = SessionLocal()

    try:
        user = User(
            email=f"celery-{unique_id}@example.com",
            password_hash="temporary-test-hash",
            full_name="Celery Integration Test",
        )

        organization = Organization(
            name="Celery Integration Test",
            slug=f"celery-{unique_id}",
        )

        db.add_all([user, organization])
        db.flush()

        user_id = user.id
        organization_id = organization.id

        csv_content = (
            "topic,description\n"
            "AI,Artificial intelligence helps computers learn.\n"
            "ML,Machine learning identifies patterns in data.\n"
        )

        file_path.write_text(csv_content, encoding="utf-8")

        document = Document(
            organization_id=organization_id,
            uploaded_by=user_id,
            filename="celery-test.csv",
            storage_key=storage_key,
            content_type="text/csv",
            file_size=file_path.stat().st_size,
            status="pending",
        )

        db.add(document)
        db.commit()

        document_id = document.id

        print("Created test document:", document_id)
        print("Submitting Celery task...")

    except Exception:
        db.rollback()
        file_path.unlink(missing_ok=True)
        raise

    finally:
        db.close()

    try:
        task_result = process_document_task.delay(
            str(document_id),
            str(organization_id),
        )

        print("Celery task ID:", task_result.id)
        print("Waiting for worker...")

        result = task_result.get(timeout=180, propagate=True)

        print("\nTask result:", result)

        verify_db = SessionLocal()
        try:
            saved_document = (
                verify_db.query(Document)
                .filter(Document.id == document_id)
                .one()
            )

            chunks = (
                verify_db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == document_id)
                .all()
            )

            print("Document status:", saved_document.status)
            print("Saved chunks:", len(chunks))

            assert saved_document.status == "completed"
            assert len(chunks) == result["chunks_created"]
            assert len(chunks) > 0
            assert all(chunk.embedding is not None for chunk in chunks)

            print("\nREAL CELERY PROCESSING VERIFIED SUCCESSFULLY")

        finally:
            verify_db.close()

    finally:
        # Delete only the uniquely generated test records.
        # If the task timed out while still running, retain the
        # records rather than deleting data under an active worker.
        if task_result is None or task_result.ready():
            cleanup_db = SessionLocal()
            try:
                if document_id is not None:
                    cleanup_db.query(Document).filter(
                        Document.id == document_id
                    ).delete(synchronize_session=False)

                if organization_id is not None:
                    cleanup_db.query(Organization).filter(
                        Organization.id == organization_id
                    ).delete(synchronize_session=False)

                if user_id is not None:
                    cleanup_db.query(User).filter(
                        User.id == user_id
                    ).delete(synchronize_session=False)

                cleanup_db.commit()
            except Exception:
                cleanup_db.rollback()
                raise
            finally:
                cleanup_db.close()

            file_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
