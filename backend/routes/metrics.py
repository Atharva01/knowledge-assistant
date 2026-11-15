"""GET /metrics: Prometheus text format. Admin only (a Bearer token), so the numbers are not public; see backend/metrics.py."""
from fastapi import APIRouter, Depends, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from backend.auth import require_admin
from backend.metrics import registry
from backend.models import User

router = APIRouter(tags=["health"])


@router.get("/metrics")
def metrics(_: User = Depends(require_admin)) -> Response:
    return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)
