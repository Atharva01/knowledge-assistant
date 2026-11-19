"""The HITL settings (docs/designs/hitl-design.md): defaults only. Nothing reads them yet."""
from app import settings


def test_up_to_3_readers_start_without_approval_by_default():
    assert settings.HITL_READER_LIMIT == 3
