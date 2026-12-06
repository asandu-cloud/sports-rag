"""No script names the Mac's home folder, so the old per-league scripts run on the server too (tracker D115, task 1).

The scripts are never imported here: some of them call the API at import. Their path expressions are read with
``ast`` and evaluated on their own.
"""
import ast
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MAC = Path("/Users/sanduandrei/Desktop/Betting_RAG")
BEFORE = "7691448"  # "Start server-move task 1": the last commit with the absolute paths


def scripts():
    return [path for path in (ROOT / "Scripts").rglob("*.py") if "tests" not in path.relative_to(ROOT).parts]


SEARCHES_FOR_IT = {"Scripts/ops/env_paths_check.py"}  # looks for "/Users/" in .env values; names no folder


def test_no_script_names_the_mac_home_folder():
    named = sorted(str(path.relative_to(ROOT)) for path in scripts() if "/Users/" in path.read_text(errors="ignore"))
    named = [name for name in named if name not in SEARCHES_FOR_IT]
    assert not named, f"{len(named)} scripts still name /Users/: {named}"


def path_expressions(source):
    """{name: expression node} for module-level assignments and argparse defaults (keyed by the option's name)."""
    found = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            found[node.targets[0].id] = node.value
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument" and node.args:
            for keyword in node.keywords:
                if keyword.arg == "default" and isinstance(node.args[0], ast.Constant):
                    found[node.args[0].value] = keyword.value
    return found


def evaluate(node, namespace):
    return eval(compile(ast.Expression(node), "<path>", "eval"), dict(namespace))  # noqa: S307 - our own source


def old_files():
    try:
        listed = subprocess.run(["git", "grep", "-l", "/Users/", BEFORE, "--", "Scripts"], cwd=ROOT,
                                capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("the commit before the change is not in this clone")
    return [line.split(":", 1)[1] for line in listed.splitlines() if "/tests/" not in line and line.endswith(".py")]


def test_old_paths_resolve_to_the_same_folders():
    files = old_files()
    assert len(files) == 36
    checked = 0
    for name in files:
        old_source = subprocess.run(["git", "show", f"{BEFORE}:{name}"], cwd=ROOT, capture_output=True, text=True,
                                    check=True).stdout
        new_source = (ROOT / name).read_text()
        old, new = path_expressions(old_source), path_expressions(new_source)
        namespace = {"Path": Path, "str": str, "SEASON": "2025", "__file__": str(ROOT / name)}
        namespace["ROOT"] = evaluate(new["ROOT"], namespace) if "ROOT" in new else None
        assert namespace["ROOT"] == ROOT, name
        for key, node in old.items():
            if "/Users/" not in ast.unparse(node):
                continue
            was = Path(evaluate(node, namespace)).relative_to(MAC)
            now = Path(evaluate(new[key], namespace)).relative_to(ROOT)
            assert now == was, (name, key)
            checked += 1
    assert checked == 54
