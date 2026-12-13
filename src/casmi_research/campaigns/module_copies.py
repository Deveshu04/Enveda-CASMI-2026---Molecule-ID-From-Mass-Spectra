"""Provenance: original.

A job folder is all a job sees on the A100, so a job may hold a copy of a module of src/casmi_research/rejudge/ (rj-fpnet holds
rejudge_features.py). build_jobtest.py and build_release.py refuse a job folder in which such a copy differs from its source.
"""
import filecmp, os

SOURCES = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'rejudge'))


def stale_copies(job_dir, sources=SOURCES):
    """(copy, source) for every file under job_dir named like a .py module at the top of `sources` whose bytes differ."""
    mods = {f for f in os.listdir(sources) if f.endswith('.py') and os.path.isfile(os.path.join(sources, f))}
    out = []
    for root, dirs, files in os.walk(job_dir):
        dirs[:] = sorted(d for d in dirs if d != '__pycache__')
        for f in sorted(files):
            if f in mods and not filecmp.cmp(os.path.join(root, f), os.path.join(sources, f), shallow=False):
                out.append((os.path.join(root, f), os.path.join(sources, f)))
    return out


def refusal(job_dirs, sources=SOURCES):
    """The builders' error text for the stale copies under job_dirs, or '' when there are none."""
    stale = [x for d in job_dirs for x in stale_copies(d, sources)]
    return '\n  '.join(['NOT BUILT: a job folder holds a copy that differs from its source (copy the source over it):']
                       + [f'{c} differs from {s}' for c, s in stale]) if stale else ''
