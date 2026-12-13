#!/usr/bin/env python
# Provenance: original.
"""Whole-window retrieval with simulated spectra: where does the true structure rank?

    python atlas_bench.py --pkg <casmi26-iceberg dir> --structures <structures file> --shards <dir>/shards --out <file.json>
                          bench_np.json bench_enveda.json

For every benchmark molecule, all pool structures within 10 ppm of its mass are ranked by the mean entropy similarity
between each measured spectrum and the structure's simulated spectrum at the same collision energy (the three energies
merged for merged spectra). Query preparation and similarity are the simulator package's own (ice_runner). Molecules
whose window is not fully simulated yet are left out and counted.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

CES = (20.0, 40.0, 60.0)


def read_structures(path):
    return pd.read_parquet(path) if path.endswith('.parquet') else pd.read_csv(path)


def load_spectra(st, shards, size, pids):
    """{pid: [(mz, it) or None for each energy]} for the wanted pids, from the shard files that exist."""
    order = dict(zip(st.pid, st.order))
    want = {}
    for p in pids:
        want.setdefault(order[p] // size, set()).add(p)
    out = {}
    for s, ps in want.items():
        path = os.path.join(shards, f's{s:05d}.npz')
        if not os.path.exists(path):
            continue
        z = np.load(path)
        cnt = z['cnt'].astype(np.int64)
        end = np.cumsum(cnt.ravel()).reshape(cnt.shape)
        start, mz, it = end - cnt, z['mz'], z['it']
        for i, p in enumerate(z['pid'].tolist()):
            if p in ps:
                out[p] = [(mz[start[i, j]:end[i, j]].astype(np.float64), it[start[i, j]:end[i, j]].astype(np.float64))
                          if cnt[i, j] else None for j in range(cnt.shape[1])]
    return out


def rank_of(scores, truth):
    t = scores[truth]
    others = [v for p, v in scores.items() if p != truth]
    return 1 + sum(v > t for v in others) + 0.5 * sum(v == t for v in others)


def summary(ranks, sizes):
    r = np.array(ranks, float)
    if not len(r):
        return dict(molecules=0)
    return dict(molecules=len(r), mrr=round(float((1 / r).mean()), 4), top1=round(float((r <= 1).mean()), 4),
                top5=round(float((r <= 5).mean()), 4), top25=round(float((r <= 25).mean()), 4),
                median_candidates=float(np.median(sizes)), chance_top1=round(float(np.mean([1 / n for n in sizes])), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True); ap.add_argument('--structures', required=True); ap.add_argument('--shards', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--shard-size', type=int, default=500); ap.add_argument('bench', nargs='+')
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.pkg))
    import ice_runner as R
    st = read_structures(a.structures)
    formula = dict(zip(st.pid, st.formula))
    report = {}
    for path in a.bench:
        b = json.load(open(path))
        spectra = load_spectra(st, a.shards, a.shard_size, {p for m in b['molecules'] for p in m['window']})
        rows = []
        for m in b['molecules']:
            if any(p not in spectra for p in m['window']):
                continue
            queries = [R.prep_spectrum(sp) + (tuple(sp['ce']),) for sp in m['spectra']]
            scores = {}
            for p in m['window']:
                sims, prepared = [], {}
                for qm, qp, ce in queries:
                    if ce not in prepared:
                        parts = [spectra[p][CES.index(c)] for c in ce]
                        if any(x is None for x in parts):
                            prepared[ce] = None
                        else:
                            mz, it = parts[0] if len(parts) == 1 else R.merge(parts)
                            prepared[ce] = R.prep_query(np.asarray(mz, np.float64), np.asarray(it, np.float64), R.FLOOR, R.TOPK, R.POWER, R.ENTW)
                    if prepared[ce] is not None:
                        s = R.entropy_sim(qm, qp, prepared[ce][0], prepared[ce][1], R.TOL, R.PPM)
                        if np.isfinite(s):
                            sims.append(float(s))
                scores[p] = float(np.mean(sims)) if sims else float('-inf')
            t = m['truth_pid']
            same = {p: v for p, v in scores.items() if formula[p] == formula[t]}
            rows.append(dict(mid=m['mid'], rank=rank_of(scores, t), n=len(scores), rank_same_formula=rank_of(same, t), n_same_formula=len(same),
                             truth_score=None if scores[t] == float('-inf') else round(scores[t], 4), spectra=len(queries)))
        report[b['name']] = dict(note=b['note'], ppm=b['ppm'], molecules_total=len(b['molecules']), molecules_complete=len(rows),
                                 whole_window=summary([r['rank'] for r in rows], [r['n'] for r in rows]),
                                 same_formula=summary([r['rank_same_formula'] for r in rows], [r['n_same_formula'] for r in rows]),
                                 truth_without_spectrum=sum(r['truth_score'] is None for r in rows), per_molecule=rows)
        print(b['name'], f"{len(rows)}/{len(b['molecules'])} molecules complete")
        for k in ('whole_window', 'same_formula'):
            print('  ', k, report[b['name']][k])
    json.dump(report, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
