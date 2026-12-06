"""The skip helper for tests that read the Research/ archive, which the server does not have (tracker D115)."""
import pytest

from Scripts.tests import research_archive


def test_a_missing_archive_folder_skips_the_module(tmp_path, monkeypatch):
    monkeypatch.setattr(research_archive, "RESEARCH", tmp_path)
    (tmp_path / "here-2026-09-28").mkdir()
    research_archive.require("here-2026-09-28")  # present: nothing happens
    with pytest.raises(pytest.skip.Exception, match="not-here-2026-09-29"):
        research_archive.require("here-2026-09-28", "not-here-2026-09-29")
