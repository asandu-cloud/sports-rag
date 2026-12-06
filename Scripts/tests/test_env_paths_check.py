"""The .env check for Mac paths on the server: keys and kinds only, never a value (tracker D115)."""
from Scripts.ops import env_paths_check


def test_it_names_mac_paths_by_key_and_kind_and_never_prints_a_value(tmp_path, capsys):
    env = tmp_path / ".env"
    env.write_text(
        "DATABASE_URL=sqlite:////Users/someone/Desktop/Betting_RAG/Index/platform.db\n"
        'DOCUMENT_STORE_PATH="/Users/someone/Desktop/Betting_RAG/Index/documents.sqlite3"\n'
        "REMOTE=https://example.invalid/Users/x\n"
        "API_KEY=secret-Users-value-123\n"
        "DOCUMENT_STORE=sqlite\n"
        "EMPTY=\n"
    )
    assert env_paths_check.main(["--env", str(env)]) == 1
    out = capsys.readouterr().out
    assert "DATABASE_URL: a SQLite URL" in out and "DOCUMENT_STORE_PATH: a path" in out and "REMOTE: a URL" in out
    assert "API_KEY" not in out and "DOCUMENT_STORE:" not in out
    assert "/Users/" not in out and "someone" not in out and "secret" not in out and "example" not in out


def test_a_clean_env_passes(tmp_path, capsys):
    env = tmp_path / ".env"
    env.write_text("DATABASE_URL=sqlite:////srv/spix/Index/platform.db\nDOCUMENT_STORE=sqlite\n")
    assert env_paths_check.main(["--env", str(env)]) == 0
    assert "No .env value points into a Mac home folder" in capsys.readouterr().out


def test_a_missing_env_is_an_error_not_a_pass(tmp_path, capsys):
    assert env_paths_check.main(["--env", str(tmp_path / "nope.env")]) == 2
