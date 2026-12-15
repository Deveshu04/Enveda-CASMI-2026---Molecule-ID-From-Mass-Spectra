"""Provenance: original.

Cross-references in the README and docs/: figures, citation keys, relative links, Table 1 and the credits."""
import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DOCS = sorted([REPO / "README.md", *(REPO / "docs").glob("*.md"), *(REPO / "src").rglob("README.md"), REPO / "results" / "README.md"])
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


def text(p):
    return p.read_text(encoding="utf-8")


def test_figure_refs_exist():
    allmd = "\n".join(text(p) for p in DOCS)
    cited = {int(n) for n in re.findall(r"\bFig\. (\d+)", allmd)}
    assert cited == {1, 2, 3, 4, 5, 6, 7}
    for n in cited:
        assert list((REPO / "figures").glob(f"fig{n}_*")), n
        assert re.search(rf"^Figure {n}\. ", allmd, re.M), f"caption of Figure {n}"


def test_citation_keys_exist():
    refs = text(REPO / "docs" / "references.md")
    anchors = set(re.findall(r'<a id="([\w-]+)"></a>', refs))
    for p in DOCS:
        for target in LINK.findall(text(p)):
            if "references.md#" in target:
                assert target.split("#", 1)[1] in anchors, f"{p.name}: {target}"


def test_relative_links_resolve():
    for p in DOCS:
        for target in LINK.findall(text(p)):
            if target.startswith(("http://", "https://", "#")):
                continue
            path = (p.parent / target.split("#", 1)[0]).resolve()
            assert path.exists(), f"{p.relative_to(REPO)}: {target}"


def test_readme_table_matches():
    assert text(REPO / "figures" / "table1_results.md").strip() in text(REPO / "README.md")


def test_credits_cover_bases():
    readme = text(REPO / "README.md")
    credits = readme[readme.index("## Credits"):]
    for author in pd.read_csv(REPO / "results" / "bases.csv").author:
        assert author.split(" (")[0] in credits, author
