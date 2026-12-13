"""Provenance: original.

Repository hygiene: no internal identifiers, credentials or challenge data in the tree. Terms that must not be written into
the repository itself (account names, private dataset prefixes) are read from the file named by HYGIENE_EXTRA_FILE, else
from the untracked `.hygiene-local`, one regular expression per line."""
import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache"}
SKIP_FILES = {".hygiene-local", "tests/test_hygiene.py"}
BINARY = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".ico"}
DENY = [re.compile(p, re.IGNORECASE) for p in (
    r"hybrid\d+", r"\bprobe", r"leaderboard", r"\bmedals?\b", r"HANDOFF", r"AGENTS\.md", r"\bclaude\b", r"co-authored-by",
    r"ghp_[A-Za-z0-9]{20,}", r"github_pat_[A-Za-z0-9_]{20,}", r"hf_[A-Za-z0-9]{30,}", r'"key"\s*:\s*"[0-9a-f]{32}"',
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"\.scratch", r"COORD\.md", r"\blb\d{3}\b", r"(?-i:\bagents?\b)")]
IDENTIFIERS = [re.compile(p, re.M) for p in (r'"[A-Z]{14}"\s*:', r"(?:^|,)[A-Z]{14},")]  # InChIKey14 as a JSON key or CSV field
KAGGLE = re.compile(r"\bkaggle\b", re.IGNORECASE)
KAGGLE_JSON = re.compile(r"kaggle\.json", re.IGNORECASE)
KAGGLE_PATHS = ("docs/references.md", "results/bases.csv", "THIRD_PARTY_NOTICES.md")
KAGGLE_PREFIXES = ("src/", "tests/")
README_SECTIONS = re.compile(r"^#+ .*(credits|acknowledgements)", re.IGNORECASE)


def extra_terms():
    f = os.environ.get("HYGIENE_EXTRA_FILE") or REPO / ".hygiene-local"
    f = Path(f)
    if not f.is_file():
        return []
    return [re.compile(t.strip(), re.IGNORECASE) for t in f.read_text(encoding="utf-8").splitlines() if t.strip()]


def outside_readme_sections(text):
    keep, allowed = [], False
    for line in text.splitlines():
        if line.startswith("#"):
            allowed = bool(README_SECTIONS.match(line))
        if not allowed:
            keep.append(line)
    return "\n".join(keep)


def scan_text(text, path):
    """Violations in `text`, a file at repository-relative `path` (posix) or a commit message."""
    found = [f"{path}: {r.pattern}" for r in DENY + IDENTIFIERS + extra_terms() if r.search(text)]
    if KAGGLE_JSON.search(text) and not path.startswith("src/"):
        found.append(f"{path}: kaggle.json")
    if path in KAGGLE_PATHS or path.startswith(KAGGLE_PREFIXES):
        return found
    body = outside_readme_sections(text) if path == "README.md" else text
    if KAGGLE.search(body):
        found.append(f"{path}: kaggle outside credits, references and code")
    return found


def rel(p):
    return p.relative_to(REPO).as_posix()


def repo_files():
    return [p for p in REPO.rglob("*") if p.is_file() and not SKIP_DIRS & set(p.relative_to(REPO).parts)
            and rel(p) not in SKIP_FILES]


def read(p):
    return "" if p.suffix.lower() in BINARY else p.read_text(encoding="utf-8", errors="ignore")


def test_scan_flags_internal_terms():
    assert scan_text("built by hybrid94 from probe46", "x.md")
    assert scan_text("Co-Authored-By: someone", "msg")
    assert scan_text("token ghp_" + "a" * 36, "x.py")
    assert not scan_text("Isomer-aware structure identification", "README.md")


def test_scan_flags_identifiers_and_internal_paths():
    assert scan_text('{"IHYLMNWQQGXGJT": 3}', "x.json")
    assert scan_text("order,pid,key\n0,270229,IHYLMNWQQGXGJT,CCO", "x.csv")
    assert scan_text("see .scratch/a100prep/COORD.md", "x.py")
    assert scan_text("base ref/lb479-midx", "x.py")
    assert scan_text("False only when an agent asks", "x.py")
    assert not scan_text("PYTHONWARNINGS EDGEUNPARSABLE", "x.py")


def test_extra_terms_file(tmp_path, monkeypatch):
    extra = tmp_path / "terms"
    extra.write_text("someuser\n", encoding="utf-8")
    monkeypatch.setenv("HYGIENE_EXTRA_FILE", str(extra))
    assert scan_text("someuser/casmi26-mist-nce", "x.py")
    assert not scan_text("anotheruser/casmi26-mist-nce", "x.py")


def test_kaggle_word_only_where_allowed():
    assert scan_text("our leaderboard score on Kaggle", "docs/02-baseline-pipeline.md")
    assert scan_text("trained on Kaggle GPUs", "docs/03-contrastive-encoders.md")
    assert not scan_text("https://www.kaggle.com/code/a/b", "docs/references.md")
    assert not scan_text("KAGGLE_USER = 'x'", "src/casmi_research/config.py")
    readme = "# Title\n\nPlain text.\n\n## Acknowledgements\n\nKaggle and AIKosh.\n\n## Licence\n\nMIT\n"
    assert not scan_text(readme, "README.md")
    assert scan_text(readme.replace("Plain text.", "Kaggle text."), "README.md")


def test_tree_is_clean():
    found = [v for p in repo_files() for v in scan_text(read(p), rel(p))]
    assert found == []


def test_no_competition_data():
    for p in repo_files():
        assert p.suffix not in {".parquet", ".npz", ".npy", ".pt", ".pkl", ".zip"}, rel(p)
        assert p.stat().st_size <= 5_000_000, rel(p)
        assert not re.search(r"\bm_[0-9a-f]{6}\b", read(p)), rel(p)
