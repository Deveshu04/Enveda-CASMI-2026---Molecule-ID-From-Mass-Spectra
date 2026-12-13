#!/usr/bin/env python
# Provenance: original.
"""Session report from the files the job wrote: SESSION_REPORT.md (and session_report.png when matplotlib is present).

    python atlas_report.py --out <dir> --structures <structures file> --session-start <unix time> [--session-end <unix time>]

Every number is read from progress_w*.jsonl, skipped_w*.jsonl, env.json, sync.jsonl, gpu_log.csv and bench_results.json; nothing is
estimated except the projection at the end, which is labelled as one.
"""
import argparse, glob, json, os, time
import numpy as np, pandas as pd

IST = 5.5 * 3600


def clock(t):
    return time.strftime('%Y-%m-%d %H:%M', time.gmtime(t + IST)) + ' IST'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--structures', required=True)
    ap.add_argument('--session-start', type=float, required=True); ap.add_argument('--session-end', type=float, default=0.0)
    ap.add_argument('--shard-size', type=int, default=500)
    a = ap.parse_args()
    st = pd.read_parquet(a.structures) if a.structures.endswith('.parquet') else pd.read_csv(a.structures)
    rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(a.out, 'progress_w*.jsonl'))) for l in open(f) if l.strip()]
    now = [r for r in rows if r['t'] >= a.session_start]
    skips = [json.loads(l) for f in sorted(glob.glob(os.path.join(a.out, 'skipped_w*.jsonl'))) for l in open(f) if l.strip()]
    env = json.load(open(os.path.join(a.out, 'env.json'))) if os.path.exists(os.path.join(a.out, 'env.json')) else {}
    shards = len([f for f in os.listdir(os.path.join(a.out, 'shards')) if f.endswith('.npz') and '.tmp' not in f])
    L = ['# CASMI26 A100 session report', '', f'Generated {clock(time.time())}. Session start {clock(a.session_start)}'
         + (f', end {clock(a.session_end)}.' if a.session_end else '.'), '']
    L += ['## Job', '',
          'Simulated MS/MS spectra (ICEBERG 2.1, MassSpecGym checkpoint, package `ahmedberatozer/casmi26-iceberg`) for structures of the '
          'competition candidate pool, as [M+H]+ on a QTOF at 20, 40 and 60 eV: the acquisition scheme of the hidden test set. '
          'Structures are processed in shards of 500; a finished shard is never recomputed, so sessions continue one another.', '']
    if env:
        L += ['## Machine', '', '| item | value |', '|---|---|'] + [f'| {k} | {v} |' for k, v in env.items()] + ['']
    L += ['## Output', '', '| | this session | all sessions |', '|---|---|---|']
    for name, key in (('shards', None), ('structures', 'structures'), ('structures with spectra', 'with_spectra'),
                      ('structures rejected by the simulator', 'rejected'), ('spectra predicted', 'predictions'), ('predictions failed', 'failed')):
        L.append(f'| {name} | {len(now) if key is None else sum(r[key] for r in now)} | {len(rows) if key is None else sum(r[key] for r in rows)} |')
    done = sum(r['structures'] for r in rows)
    L += ['', f'Shard files present: {shards}. Pool structures in the job: {len(st)}; simulated so far: {done} ({100 * done / len(st):.1f}%).'
          + (f' Shards skipped because more than 20% of their predictions failed: {len({r["shard"] for r in skips if r["t"] >= a.session_start})} '
             f'this session, {len({r["shard"] for r in skips})} in all sessions; a skipped shard has no file, so a later session retries it.' if skips else ''), '']
    if now:
        t0, t1 = min(r['t'] - r['seconds'] for r in now), max(r['t'] for r in now)
        wall, total = t1 - t0, sum(r['predictions'] for r in now)
        workers = sorted({r['worker'] for r in now})
        L += ['## Throughput', '', f'Compute window {clock(t0)} to {clock(t1)}: {wall / 60:.1f} min, {total / wall:.1f} spectra/s with {len(workers)} worker '
              f'processes on {now[0]["gpu"]}. Time inside the model call: {100 * sum(r["model_seconds"] for r in now) / sum(r["seconds"] for r in now):.0f}% '
              f'of worker time. Peak GPU memory of one worker: {max(r["gpu_mem_gb"] for r in now)} GB.', '',
              '| worker | device | shards | spectra/s | peak GB | last batch |', '|---|---|---|---|---|---|']
        for w in workers:
            x = [r for r in now if r['worker'] == w]
            L.append(f'| {w} | {x[0]["device"]} | {len(x)} | {sum(r["predictions"] for r in x) / sum(r["seconds"] for r in x):.1f} | {max(r["gpu_mem_gb"] for r in x)} | {x[-1]["batch"]} |')
        edges = np.arange(t0, t1, 900)
        L += ['', '| 15 min from | spectra | spectra/s |', '|---|---|---|']
        for lo in edges:
            n = sum(r['predictions'] for r in now if lo <= r['t'] < lo + 900)
            L.append(f'| {clock(lo)[11:16]} | {n} | {n / min(900, t1 - lo):.1f} |')
        L.append('')
        gpu = os.path.join(a.out, 'gpu_log.csv')
        if os.path.exists(gpu):
            g = pd.read_csv(gpu, skipinitialspace=True)
            util = pd.to_numeric(g[[c for c in g.columns if 'utilization' in c][0]], errors='coerce')
            mem = pd.to_numeric(g[[c for c in g.columns if 'memory.used' in c][0]], errors='coerce')
            L += [f'nvidia-smi, {len(g)} samples: memory used median {mem.median():.0f} MiB, max {mem.max():.0f} MiB; utilization '
                  + (f'median {util.median():.0f}%, mean {util.mean():.0f}%.' if util.notna().any() else 'not reported for this device (MIG slices do not expose it).'), '']
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            ts = np.sort([r['t'] for r in now]); cum = np.cumsum([r['structures'] for r in sorted(now, key=lambda r: r['t'])])
            fig, ax = plt.subplots(figsize=(8, 3.2))
            ax.plot((ts - t0) / 60, cum, color='#1f4e79'); ax.set_xlabel('minutes since first shard'); ax.set_ylabel('structures simulated')
            ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(os.path.join(a.out, 'session_report.png'), dpi=130)
            L += ['![structures simulated over time](session_report.png)', '']
        except Exception as e:
            L += [f'(no chart: {type(e).__name__})', '']
        left = len(st) - done
        L += ['## Projection (estimate)', '', f'{left} structures remain. At this session\'s measured rate that is {left * 3 / (total / wall) / 3600:.1f} h on this slice.', '']
    bench = os.path.join(a.out, 'bench_results.json')
    if os.path.exists(bench):
        b = json.load(open(bench))
        L += ['## Benchmark: can the simulated spectra identify a measured molecule?', '',
              'Every pool structure within 10 ppm of the molecule\'s mass is ranked by entropy similarity between the measured timsTOF spectra and its simulated spectra.', '',
              '| set | molecules | candidates (median) | MRR | top 1 | top 5 | top 25 | chance top 1 |', '|---|---|---|---|---|---|---|---|']
        for name, r in b.items():
            for scope in ('whole_window', 'same_formula'):
                s = r[scope]
                if s.get('molecules'):
                    L.append(f'| {name}, {scope.replace("_", " ")} | {s["molecules"]} of {r["molecules_total"]} | {s["median_candidates"]:.0f} | {s["mrr"]:.3f} | {s["top1"]:.3f} | {s["top5"]:.3f} | {s["top25"]:.3f} | {s["chance_top1"]:.3f} |')
        L += [''] + [f'- {name}: {r["note"]}.' for name, r in b.items()] + ['']
    sync = os.path.join(a.out, 'sync.jsonl')
    if os.path.exists(sync):
        s = [json.loads(l) for l in open(sync) if l.strip()]
        ok = [x for x in s if x['ok']]
        L += ['## Preservation', '', f'{len(ok)} of {len(s)} uploads to the private Kaggle dataset succeeded and were read back.'
              + (f' Last verified upload: {ok[-1]["shards"]} shards, {ok[-1]["bytes"] / 1e6:.1f} MB, at {clock(ok[-1]["t"])}.' if ok else ' None verified.'), '']
    open(os.path.join(a.out, 'SESSION_REPORT.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
