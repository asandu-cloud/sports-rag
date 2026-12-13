"""deploy/rollback.sh, the emergency way back to a release that ran (tracker D149, task 7).

It runs here on a throwaway repo with a bare origin, as it would in the Mac's main folder."""
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ROLLBACK = ROOT / "deploy" / "rollback.sh"
TAG = "prod-2026-12-10-2233"
GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
           "GIT_CONFIG_GLOBAL": "/dev/null"}


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                          env={**os.environ, **GIT_ENV}).stdout.strip()


def rollback(cwd, *args):
    return subprocess.run(["bash", str(ROLLBACK), *args], cwd=cwd, capture_output=True, text=True,
                          env={**os.environ, **GIT_ENV})


def commit(work, files, message, remove=()):
    for name, text in files.items():
        (work / name).write_text(text)
    for name in remove:
        git(work, "rm", "-q", name)
    git(work, "add", ".")
    git(work, "commit", "-q", "-m", message)
    return git(work, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    origin, mac = tmp_path / "origin.git", tmp_path / "mac"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    git(tmp_path, "clone", "-q", str(origin), str(mac))
    git(mac, "checkout", "-q", "-b", "main")
    released = commit(mac, {"app.py": "v1\n", "old.py": "kept\n", "notes.txt": "the owner's\n",
                             "data.json": "{}\n"}, "release one")
    git(mac, "tag", "-a", TAG, "-m", "Production release that ran", released)
    commit(mac, {"app.py": "v2\n", "new.py": "added\n"}, "work after the release", remove=["old.py"])
    git(mac, "push", "-q", "origin", "main", f"{released}:refs/heads/production", "--tags")
    git(mac, "fetch", "-q", "origin")
    return mac


def test_one_commit_takes_main_back_to_the_tagged_tree_and_fast_forwards_production(repo, tmp_path):
    before = git(repo, "rev-parse", "HEAD")
    result = rollback(repo, TAG)
    assert result.returncode == 0, result.stderr
    head = git(repo, "rev-parse", "HEAD")
    assert git(repo, "rev-parse", "HEAD^") == before and git(repo, "rev-list", "--count", f"{before}..HEAD") == "1"
    assert git(repo, "rev-parse", "HEAD^{tree}") == git(repo, "rev-parse", f"{TAG}^{{tree}}")
    assert (repo / "app.py").read_text() == "v1\n" and (repo / "old.py").exists() and not (repo / "new.py").exists()
    assert TAG in git(repo, "log", "-1", "--format=%s")
    assert "git push origin main" in result.stdout and f"git push origin {head}:production" in result.stdout
    git(repo, "push", "-q", "origin", "main", f"{head}:production")  # a fast-forward: deploy.sh's --ff-only works
    server = tmp_path / "server"
    git(tmp_path, "clone", "-q", "-b", "production", str(tmp_path / "origin.git"), str(server))
    assert git(server, "rev-parse", "HEAD") == head


def test_nothing_to_do_when_main_already_has_that_tree(repo):
    assert rollback(repo, TAG).returncode == 0
    head = git(repo, "rev-parse", "HEAD")
    again = rollback(repo, TAG)
    assert again.returncode == 0 and "nothing to do" in again.stdout and git(repo, "rev-parse", "HEAD") == head


def unknown_tag(repo):
    return ["prod-2026-01-01-0000"]


def bad_name(repo):
    return ["v1.0"]


def other_branch(repo):
    git(repo, "checkout", "-q", "-b", "elsewhere")
    return [TAG]


def dirty_file_the_rollback_changes(repo):
    (repo / "app.py").write_text("half done\n")
    return [TAG]


def staged_file_the_rollback_changes(repo):
    (repo / "new.py").write_text("staged\n")
    git(repo, "add", "new.py")
    return [TAG]


def production_ahead(repo):
    other = repo.parent / "other"
    git(repo.parent, "clone", "-q", "-b", "production", str(repo.parent / "origin.git"), str(other))
    commit(other, {"hotfix.py": "x\n"}, "a commit main lacks")
    git(other, "push", "-q", "origin", "production")
    git(repo, "fetch", "-q", "origin")
    return [TAG]


def no_production_ref(repo):
    git(repo, "update-ref", "-d", "refs/remotes/origin/production")
    return [TAG]


@pytest.mark.parametrize("setup, code", [(bad_name, 2), (unknown_tag, 1), (other_branch, 1),
                                         (dirty_file_the_rollback_changes, 1), (staged_file_the_rollback_changes, 1),
                                         (production_ahead, 1), (no_production_ref, 1)])
def test_each_refusal_leaves_head_where_it_was(repo, setup, code):
    args = setup(repo)
    before = git(repo, "rev-parse", "HEAD")
    result = rollback(repo, *args)
    assert result.returncode == code and result.stderr.strip()
    assert git(repo, "rev-parse", "HEAD") == before
    if setup in (dirty_file_the_rollback_changes, staged_file_the_rollback_changes):
        assert ("app.py" if setup is dirty_file_the_rollback_changes else "new.py") in result.stderr


def test_unrelated_uncommitted_changes_let_it_through_and_stay_as_they_were(repo):
    # The Mac's main folder always carries tracked changes that aren't ours (Index/*.json, README.md, 13 Dec).
    (repo / "notes.txt").write_text("edited by hand\n")
    (repo / "data.json").unlink()
    before = git(repo, "rev-parse", "HEAD")
    result = rollback(repo, TAG)
    assert result.returncode == 0, result.stderr
    assert git(repo, "rev-parse", "HEAD^") == before
    assert git(repo, "rev-parse", "HEAD^{tree}") == git(repo, "rev-parse", f"{TAG}^{{tree}}")
    assert (repo / "notes.txt").read_text() == "edited by hand\n" and not (repo / "data.json").exists()
    assert sorted(line.strip() for line in git(repo, "status", "--porcelain").splitlines()) == ["D data.json",
                                                                                              "M notes.txt"]
