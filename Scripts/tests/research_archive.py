"""Skip a test module that reads the Research/ archive where its folders are absent (tracker D115).

The server has no Research/ (it is never seeded), so the Phase 4 archive tests skip there and run on the Mac. Call
``require`` at the top of the module, before anything that opens an archive file at import time.
"""
from pathlib import Path

import pytest

RESEARCH = Path(__file__).resolve().parents[2] / "Research"


def require(*folders: str) -> None:
    missing = [folder for folder in folders if not (RESEARCH / folder).exists()]
    if missing:
        pytest.skip(f"research archive not here: {', '.join(missing)}", allow_module_level=True)
