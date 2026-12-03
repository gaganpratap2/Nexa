from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["application"] == "NEXA"
    assert data["version"] == "0.1.0"


def test_application_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_api_v1_health():
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["service"] == "nexa-api"

