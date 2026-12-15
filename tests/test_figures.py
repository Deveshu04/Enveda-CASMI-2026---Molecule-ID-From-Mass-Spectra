"""Provenance: original.

The figures and Table 1 are regenerated from results/ and match the committed copies."""
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FIGURES = ["fig2_progression", "fig3_contribution", "fig4_benchmark", "fig5_threshold", "fig6_timeline",
           "fig7_public_private"]
OUTPUTS = [f"{f}.{ext}" for f in FIGURES for ext in ("png", "svg")] + ["table1_results.md"]


def make_figures():
    spec = importlib.util.spec_from_file_location("make_figures", REPO / "scripts" / "make_figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_outputs_written(tmp_path):
    written = make_figures().main(tmp_path)
    assert sorted(p.name for p in written) == sorted(OUTPUTS)
    assert all((tmp_path / name).stat().st_size > 0 for name in OUTPUTS)


def test_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    make_figures().main(a)
    make_figures().main(b)
    for name in OUTPUTS:
        if not name.endswith(".png"):
            assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_committed_figures_current(tmp_path):
    make_figures().main(tmp_path)
    for name in OUTPUTS:
        if not name.endswith(".png"):
            assert (tmp_path / name).read_bytes() == (REPO / "figures" / name).read_bytes(), name


def test_table_rows():
    table = (REPO / "figures" / "table1_results.md").read_text(encoding="utf-8")
    assert "| Own pipeline | Post-hoc documentation prior | | 0.373 | 0.364 | | |" in table
    assert "0.532" in table and "C17" in table
