"""Provenance: original.

Every source file parses, names its provenance, and every repository path it names exists."""
import ast
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "casmi_research"
TOPICS = ["baseline", "encoders", "isomers", "rejudge", "integration", "benchmark", "campaigns"]
CODE_DIRS = [REPO / "src", REPO / "scripts", REPO / "tests"]
TEXT_SUFFIXES = {".py", ".md", ".json", ".sh", ".txt", ".toml", ".yml", ".yaml"}
PATH = re.compile(r"(?<![\w/.-])((?:src|scripts|tests|docs|results|figures|a100|analysis|tools|kernels|kaggle_runs)/[\w./-]*?"
                  r"\.(?:py|md|json|sh|ipynb|csv))\b")
EXTERNAL_PATHS = {"src/mist/artifacts.json"}  # a path inside the MIST source release
RUNTIME_MODULES = {"ice_runner.py", "gl_runner.py"}  # shipped inside the ICEBERG and GLACIER packages read at run time


def python_files():
    return sorted(p for d in CODE_DIRS for p in d.rglob("*.py") if "__pycache__" not in p.parts)


def text_files():
    roots = CODE_DIRS + [REPO / "docs"]
    files = [p for d in roots if d.exists() for p in d.rglob("*") if p.is_file() and p.suffix in TEXT_SUFFIXES]
    return sorted(files + [REPO / "README.md"])


def test_topics_present():
    assert [t for t in TOPICS if not (SRC / t / "README.md").is_file()] == []


def test_every_file_parses():
    bad = []
    for p in python_files():
        try:
            ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError as e:
            bad.append(f"{p.relative_to(REPO)}: {e}")
    assert bad == []


def test_provenance_line():
    missing = [p.relative_to(REPO).as_posix() for p in python_files()
               if not re.search(r"Provenance: (original\.|adapted from )", "\n".join(p.read_text(encoding="utf-8").splitlines()[:10]))]
    assert missing == []


def test_referenced_paths_resolve():
    unresolved = sorted({f"{p.relative_to(REPO).as_posix()}: {m}" for p in text_files()
                         for m in PATH.findall(p.read_text(encoding="utf-8", errors="ignore"))
                         if m not in EXTERNAL_PATHS and not (REPO / m).exists()})
    assert unresolved == []


def test_sibling_files_resolve():
    """Files a module opens next to itself (`with_name`, `spec_from_file_location`, joins on its own folder) exist."""
    sibling = re.compile(r"""(?:with_name\(|spec_from_file_location\(\s*['"][\w.-]+['"],\s*[^)]*?['"])([\w.-]+\.py)['"]""")
    missing = []
    for p in python_files():
        for name in sibling.findall(p.read_text(encoding="utf-8")):
            if name not in RUNTIME_MODULES and not (p.parent / name).exists() and not list(REPO.rglob(name)):
                missing.append(f"{p.relative_to(REPO).as_posix()}: {name}")
    assert missing == []

