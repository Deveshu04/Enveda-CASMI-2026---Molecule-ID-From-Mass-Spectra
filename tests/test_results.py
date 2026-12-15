"""Provenance: original.

Schema and key values of the curated result tables in results/."""
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
PROGRESSION_COLUMNS = ["date", "phase", "configuration", "score", "private", "base_key", "base_score", "base_private",
                       "base_score_source", "component"]


def load(name):
    return pd.read_csv(RESULTS / name, keep_default_na=False)


def test_progression_schema():
    p, bases = load("progression.csv"), load("bases.csv")
    assert list(p.columns) == PROGRESSION_COLUMNS
    assert p.score.between(0, 1).all()
    assert pd.to_numeric(p.private, errors="coerce").between(0, 1).all()
    assert pd.to_datetime(p.date).is_monotonic_increasing
    assert set(p.phase) == {"own_pipeline", "integration"}
    assert set(p.base_score_source) <= {"own_verbatim", "published", "none"}
    own = p[p.phase == "own_pipeline"]
    assert (own.base_key == "").all() and (own.base_score_source == "none").all()
    integ = p[p.phase == "integration"]
    assert set(integ.base_key) <= set(bases.key)
    assert (integ.base_score_source != "none").all()
    assert not p.duplicated(["configuration", "base_key"]).any()


def test_private_scores():
    """The private split (about 69% of the hidden set) against the public one (about 31%)."""
    p = load("progression.csv")
    priv = pd.to_numeric(p.private)
    assert priv.max() == 0.386                                   # best of every submission, and not one we selected
    selected = p[p.configuration == "Arm b, GLACIER swaps and unanimity swap"]
    assert float(selected.private.iloc[0]) == 0.384 and float(selected.score.iloc[0]) == 0.532
    verbatim = p[(p.base_key == "C17") & (p.component == "none")]
    assert float(verbatim.private.iloc[0]) == 0.370              # our cells were worth +0.014 private, 0.000 public
    own = p[p.phase == "own_pipeline"]
    assert float(own[own.score == 0.373].private.iloc[0]) == 0.364


def test_progression_milestones():
    p = load("progression.csv")
    assert p[p.phase == "own_pipeline"].score.max() == 0.373
    assert p.score.max() == 0.532
    losing = p[(p.score == 0.403) & (p.base_score.astype(str) == "0.456")]
    assert len(losing) == 1
    for base in (0.531, 0.532):
        on_base = p[p.base_score.astype(str) == str(base)]
        assert (on_base.score == base).any()


def test_bases_table():
    b = load("bases.csv")
    assert list(b.columns) == ["key", "author", "title", "url", "licence", "published_score"]
    assert list(b.key) == [f"C{i}" for i in range(1, len(b) + 1)]
    assert b.url.str.startswith("https://www.kaggle.com/code/").all()


def test_benchmark_aggregates():
    s, t = load("benchmark_scorers.csv"), load("benchmark_threshold.csv")
    assert list(s.columns) == ["subset", "scorer", "n", "top1"]
    assert list(t.columns) == ["subset", "threshold", "net", "net_lo", "net_hi", "h", "f"]
    assert s.top1.between(0, 1).all()
    assert {"enveda-np-examples", "enveda-180"} <= set(s.subset)
    assert (t.net_lo <= t.net).all() and (t.net <= t.net_hi).all()


def test_workstreams():
    w = load("workstreams.csv")
    assert list(w.columns) == ["workstream", "start", "end", "summary"]
    assert len(w) == 6
    assert (pd.to_datetime(w.start) <= pd.to_datetime(w.end)).all()
