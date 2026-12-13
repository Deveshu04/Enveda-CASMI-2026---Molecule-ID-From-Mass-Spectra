#!/usr/bin/env python
# Provenance: original.
"""ICEBERG spectra for candidate structures, in resumable shards.

    python atlas_worker.py --pkg <casmi26-iceberg dir> --structures structures.parquet --out <dir> [--site <dir>]
                           [--worker K --workers N | --claim] [--device cuda:0] [--threads T] [--stop-at <unix time>]
                           [--stop-file <path>] [--max-shards M]

Shard s holds the structures with order in [s * size, (s + 1) * size) and is written once, atomically, as
<out>/shards/sNNNNN.npz; a shard whose file exists is skipped, so a later session continues where this one stopped.
Shards are split among workers by s % workers == worker, or, with --claim, taken in order by whichever worker gets the
claim file <out>/shards/sNNNNN.claim first (a claim whose process has gone is taken over), so CPU and GPU workers and
workers started later share one shard list; a shard skipped there is marked sNNNNN.failed and not taken again.
A shard with more than 20% failed predictions is not written but logged to <out>/skipped_w<K>.jsonl, and a later session
retries it; the worker stops after 3 such shards in a row.
Each structure is predicted as [M+H]+ on a QTOF at 20, 40 and 60 eV with the package's own model, settings and
post-processing (ice_runner.Predictor: threshold 0, 100 fragments, identical m/z merged, 100 strongest peaks, max 1).
SIGTERM, the stop time, <out>/STOP or the stop file end the worker; an unfinished shard is not written.

npz: pid int32[n]; cnt uint8[n, 3] peaks per structure and energy (0 = no prediction); mz float32 and it float16,
     concatenated in (structure, energy) order with m/z ascending; ces float32[3].
"""
import os, sys

if '--threads' in sys.argv and int(sys.argv[sys.argv.index('--threads') + 1]) > 0:
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[v] = sys.argv[sys.argv.index('--threads') + 1]

import argparse, json, signal, time, types
import numpy as np, pandas as pd

CES, ADDUCT, INSTR = (20.0, 40.0, 60.0), '[M+H]+', 'QTOF'


class Stop(BaseException):
    pass


SIG = dict(pending=False, guard=False)


def on_term(*_):
    SIG['pending'] = True
    if not SIG['guard']:
        raise Stop()


def start_time(pid):
    try:
        with open(f'/proc/{pid}/stat') as f:
            s = f.read().rsplit(')', 1)[1].split()
        return '' if s[0] == 'Z' else s[19]
    except (OSError, IndexError):
        return ''


def claim(shards, s):
    path = os.path.join(shards, f's{s:05d}.claim')
    if os.path.exists(os.path.join(shards, f's{s:05d}.failed')):
        return None
    me = f'{os.getpid()}:{start_time(os.getpid())}'
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, me.encode()); os.close(fd)
            return path
        except FileExistsError:
            try:
                pid, st = open(path).read().split(':')
            except (OSError, ValueError):
                return None
            if pid.isdigit() and st and start_time(int(pid)) == st:
                return None
            try:
                os.rename(path, f'{path}.stale{os.getpid()}')
                os.remove(f'{path}.stale{os.getpid()}')
            except OSError:
                return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True); ap.add_argument('--structures', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--site', default='none'); ap.add_argument('--device', default='cuda')
    ap.add_argument('--worker', type=int, default=0); ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--claim', action='store_true', help='take shards through claim files instead of s % workers == worker')
    ap.add_argument('--shard-size', type=int, default=500); ap.add_argument('--bs', type=int, default=48)
    ap.add_argument('--threads', type=int, default=0, help='torch intra-op threads and OMP/MKL/OpenBLAS threads (0: leave as set)')
    ap.add_argument('--stop-at', type=float, default=0.0); ap.add_argument('--max-shards', type=int, default=0)
    ap.add_argument('--stop-file', default='', help='the worker ends before its next shard once this file exists')
    ap.add_argument('--tier', type=int, default=-1, help='only shards that hold a structure of this tier')
    ap.add_argument('--memfrac', type=float, default=0.0, help='cap of this process on the GPU memory, as a fraction (0: none)')
    ap.add_argument('--any-rdkit', action='store_true', help='plumbing tests only: predictions are not exact')
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, on_term)
    sys.path.insert(0, os.path.abspath(a.pkg))
    import ice_runner as R
    log = R.Log()
    shards = os.path.join(a.out, 'shards'); os.makedirs(shards, exist_ok=True)
    st = (pd.read_parquet(a.structures) if a.structures.endswith('.parquet') else pd.read_csv(a.structures))[['order', 'pid', 'smiles', 'tier']]
    assert (st.order.to_numpy() == np.arange(len(st))).all()
    n_shards = -(-len(st) // a.shard_size)
    todo = list(range(n_shards)) if a.claim else [s for s in range(n_shards) if s % a.workers == a.worker]
    if a.tier >= 0:
        has = set((st.order[st.tier == a.tier] // a.shard_size).unique())
        todo = [s for s in todo if s in has]
    rdkit_version = R.setup_env(types.SimpleNamespace(pkg=a.pkg, site=a.site, any_rdkit=a.any_rdkit), log)
    import torch
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit('cuda requested but torch.cuda.is_available() is False')
    if a.device.startswith('cuda') and a.memfrac > 0:
        torch.cuda.set_per_process_memory_fraction(a.memfrac, torch.device(a.device).index or 0)
    pred = R.Predictor(R.load_model(os.path.abspath(a.pkg), a.device, log), a.device, a.bs, log)
    gpu = torch.cuda.get_device_name(torch.device(a.device)) if a.device.startswith('cuda') else 'cpu'
    log(f'worker {a.worker}/{a.workers} on {a.device} ({gpu}), {torch.get_num_threads()} threads; torch {torch.__version__}, rdkit {rdkit_version}; '
        f'{len(todo)} of {n_shards} shards ' + ('open to claim' if a.claim else 'assigned'))
    deadline = a.stop_at if a.stop_at > 0 else float('inf')
    progress = open(os.path.join(a.out, f'progress_w{a.worker}.jsonl'), 'a')
    done, skipped, streak, held = 0, 0, 0, None
    try:
        for s in todo:
            path = os.path.join(shards, f's{s:05d}.npz')
            if os.path.exists(path):
                continue
            if (time.time() > deadline or SIG['pending'] or os.path.exists(os.path.join(a.out, 'STOP'))
                    or (a.stop_file and os.path.exists(a.stop_file)) or (a.max_shards and done >= a.max_shards)):
                break
            if a.claim:
                held = claim(shards, s)
                if held is None or os.path.exists(path):
                    continue
            rows = st.iloc[s * a.shard_size:(s + 1) * a.shard_size]
            t0, n0, f0, p0 = time.time(), pred.n_pred, pred.n_fail, pred.t_pred
            ok = [R.smiles_ok(smi)[0] for smi in rows.smiles]
            pred.bs = a.bs
            if not pred.predict({(smi, ADDUCT, INSTR, ce) for smi, good in zip(rows.smiles, ok) if good for ce in CES}, deadline):
                log('stop time reached inside a shard; it is left for the next session')
                break
            SIG['guard'] = True
            if pred.n_fail - f0 > 0.2 * max(pred.n_pred - n0, 1):
                pred.cache.clear(); skipped += 1; streak += 1
                if held:
                    open(os.path.join(shards, f's{s:05d}.failed'), 'w').close()
                    os.remove(held); held = None
                with open(os.path.join(a.out, f'skipped_w{a.worker}.jsonl'), 'a') as f:
                    f.write(json.dumps(dict(shard=s, worker=a.worker, t=round(time.time(), 1), predictions=pred.n_pred - n0, failed=pred.n_fail - f0)) + '\n')
                log(f'shard {s}: {pred.n_fail - f0} of {pred.n_pred - n0} predictions failed; shard not written'
                    + ('; 3 in a row, worker stops' if streak >= 3 else ', next shard'))
                SIG['guard'] = False
                if streak >= 3 or SIG['pending']:
                    break
                continue
            streak = 0
            cnt, mz, it = np.zeros((len(rows), len(CES)), np.uint8), [], []
            for i, smi in enumerate(rows.smiles):
                for j, ce in enumerate(CES):
                    p = pred.cache.get((smi, ADDUCT, INSTR, ce))
                    if p is not None:
                        cnt[i, j] = len(p[0]); mz.append(p[0]); it.append(p[1])
            pred.cache.clear()
            tmp = path + f'.tmp{os.getpid()}.npz'
            np.savez_compressed(tmp, pid=rows.pid.to_numpy(np.int32), cnt=cnt, ces=np.array(CES, np.float32),
                                mz=np.concatenate(mz).astype(np.float32) if mz else np.zeros(0, np.float32),
                                it=np.concatenate(it).astype(np.float16) if it else np.zeros(0, np.float16))
            os.replace(tmp, path)
            done += 1
            on_gpu = a.device.startswith('cuda')
            rec = dict(shard=s, worker=a.worker, t=round(time.time(), 1), seconds=round(time.time() - t0, 2), structures=len(rows),
                       rejected=int(len(rows) - sum(ok)), with_spectra=int((cnt > 0).any(1).sum()), predictions=pred.n_pred - n0,
                       failed=pred.n_fail - f0, model_seconds=round(pred.t_pred - p0, 2), batch=pred.bs, device=a.device, gpu=gpu,
                       gpu_mem_gb=round(torch.cuda.max_memory_allocated(torch.device(a.device)) / 2 ** 30, 2) if on_gpu else 0.0,
                       threads=torch.get_num_threads())
            progress.write(json.dumps(rec) + '\n'); progress.flush()
            if held:
                os.remove(held); held = None
            SIG['guard'] = False
            log(f'shard {s}: {rec["with_spectra"]}/{len(rows)} structures, {rec["predictions"]} predictions in {rec["seconds"]} s '
                f'({rec["predictions"] / max(rec["seconds"], 1e-9):.1f}/s), {rec["gpu_mem_gb"]} GB')
            if SIG['pending']:
                break
    except Stop:
        log('SIGTERM inside a shard; it is left for later')
    if held and os.path.exists(held):
        os.remove(held)
    log(f'worker {a.worker} finished: {done} shards written, {skipped} skipped this run')


if __name__ == '__main__':
    main()
