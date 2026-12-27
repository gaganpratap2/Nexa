
from fastapi import APIRouter
from app.api.v1.auth import router as auth_router
from app.api.v1.ask import router as ask_router
from app.api.v1.organization_access import (
    router as organization_access_router,
)
router = APIRouter()
from app.api.v1.documents import router as documents_router
from app.api.v1.search import router as search_router
from app.api.v1.usage import router as usage_router
from app.api.v1.ml_training import router as ml_training_router
from app.api.v1.ml_predictions import router as ml_predictions_router
from app.api.v1.ml_monitoring import router as ml_monitoring_router
from app.api.v1.ml_retraining import router as ml_retraining_router
from app.api.v1.ai_workflow import router as ai_workflow_router


@router.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "nexa-api",
    }


router.include_router(auth_router)
router.include_router(organization_access_router)
router.include_router(documents_router)
router.include_router(search_router)
router.include_router(ask_router)
router.include_router(usage_router)
router.include_router(ml_training_router)
router.include_router(ml_predictions_router)
router.include_router(ml_monitoring_router)
router.include_router(ml_retraining_router)
router.include_router(ai_workflow_router)

