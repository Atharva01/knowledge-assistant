"""The HITL settings (docs/designs/hitl-design.md): defaults only. Nothing reads them yet."""
from app import settings


def test_the_pause_waits_30_minutes_by_default():
    assert settings.HITL_PAUSE_MINUTES == 30
