"""Provenance: original.

pcisomer-bench: ranks every PubChem isomer of each benchmark molecule by its simulated spectra (atlas_bench.py over the
shards of pcisomer-sim) and compares the truth's rank with the MIST baseline on the same molecules. Writes RESULT.json."""
import glob, json, os, subprocess, sys

E = os.environ
OUT, INP = E['JOB_OUT'], os.path.join(E['JOB_INPUTS'], sys.argv[1] if len(sys.argv) > 1 else 'casmi26-pcisomer-inputs')
SIM = os.path.join(E['JOB_ROOT'], 'runs', sys.argv[2] if len(sys.argv) > 2 else 'pcisomer-sim')
size = (json.load(open(os.path.join(SIM, 'simulate.json'))) if os.path.exists(os.path.join(SIM, 'simulate.json')) else {}).get('shard_size', 100)
benches = sorted(glob.glob(os.path.join(INP, 'bench_pc_*.json')))
procs = {}
for b in benches:
    name = os.path.basename(b)[:-5]
    procs[name] = subprocess.Popen([sys.executable, os.path.join(E['JOB_BUNDLE'], 'atlas_bench.py'), '--pkg', E['JOB_PKG'], '--structures',
                                    os.path.join(INP, 'structures.csv'), '--shards', os.path.join(SIM, 'shards'), '--shard-size', str(size),
                                    '--out', os.path.join(OUT, f'{name}.json'), b], stdout=open(os.path.join(OUT, f'{name}.log'), 'w'), stderr=subprocess.STDOUT)
codes = {n: p.wait() for n, p in procs.items()}
base = json.load(open(os.path.join(INP, 'mist_baseline.json')))
mist = {m['mid']: m['ranks'] for m in base.get('molecules', [])}


def stats(ranks):
    return dict(molecules=len(ranks), mrr=round(sum(1 / r for r in ranks) / len(ranks), 4), top1=round(sum(r <= 1 for r in ranks) / len(ranks), 4),
                top5=round(sum(r <= 5 for r in ranks) / len(ranks), 4), top25=round(sum(r <= 25 for r in ranks) / len(ranks), 4)) if ranks else dict(molecules=0)


res, ok = {}, bool(benches)
for name, rc in codes.items():
    path = os.path.join(OUT, f'{name}.json')
    r = json.load(open(path)).get(name.replace('.json', ''), {}) if rc == 0 and os.path.exists(path) else {}
    if not r:
        r = next(iter(json.load(open(path)).values()), {}) if rc == 0 and os.path.exists(path) else {}
    rows = r.get('per_molecule', [])
    ok = ok and rc == 0 and len(rows) > 0
    ice = stats([x['rank'] for x in rows])
    combos = sorted({c for x in rows for c in mist.get(x['mid'], {})})
    vs = {c: stats([mist[x['mid']][c] for x in rows if c in mist.get(x['mid'], {})]) for c in combos}
    best = max(vs, key=lambda c: vs[c].get('mrr', 0), default=None)
    res[name] = dict(exit=rc, molecules_total=r.get('molecules_total'), molecules_complete=r.get('molecules_complete'),
                     median_candidates=r.get('whole_window', {}).get('median_candidates'), chance_top1=r.get('whole_window', {}).get('chance_top1'),
                     iceberg=ice, mist_same_molecules=vs, best_mist=best,
                     delta_mrr_vs_best_mist=round(ice['mrr'] - vs[best]['mrr'], 4) if best and ice.get('molecules') else None)
    print(name, json.dumps(res[name]))
json.dump({'pass': ok, 'note': 'pass = every bench_pc_*.json ranked at least one complete molecule; iceberg = simulated-spectra rank of the truth among '
           'its PubChem isomers, mist_same_molecules = the MIST baseline on the same molecules', 'benches': res}, open(os.path.join(OUT, 'RESULT.json'), 'w'), indent=1)
sys.exit(0 if ok else 1)
