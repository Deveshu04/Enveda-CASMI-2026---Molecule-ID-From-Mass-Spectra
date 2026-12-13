#!/usr/bin/env python
# Provenance: original.
"""Keeps the finished shards in a private Kaggle dataset and restores them at the start of a later session.

    python atlas_sync.py push    --out <dir> --dataset owner/slug --home <dir holding .kaggle/kaggle.json> [--every S --until T]
    python atlas_sync.py restore --out <dir> --dataset owner/slug --home <dir holding .kaggle/kaggle.json>

A dataset version replaces the dataset's files, so every push carries everything so far: the shards in tar files of
100 (shards_000.tar holds shards 0-99), the progress and skip files, the benchmark and report when present, and manifest.json.
The Kaggle client runs with HOME and KAGGLE_CONFIG_DIR set to --home and every other KAGGLE_* variable removed, so
credentials left on a shared machine by someone else are never picked up. Each push is read back and logged to
<out>/sync.jsonl.
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, tarfile, time

SHARD = re.compile(r's(\d{5})\.npz')
EXTRA = ('env.json', 'bench_results.json', 'SESSION_REPORT.md', 'session_report.png', 'gpu_log.csv', 'run.json')


def kaggle(home, *args, cwd=None, timeout=3600):
    env = {k: v for k, v in os.environ.items() if not k.startswith('KAGGLE_')}
    env.update(HOME=home, KAGGLE_CONFIG_DIR=os.path.join(home, '.kaggle'), PYTHONUTF8='1')
    try:
        r = subprocess.run([sys.executable, '-m', 'kaggle', *args], env=env, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr)[-1500:]
    except subprocess.TimeoutExpired:
        return 124, 'timeout'


def finished(out):
    return sorted(f for f in os.listdir(os.path.join(out, 'shards')) if SHARD.fullmatch(f)) if os.path.isdir(os.path.join(out, 'shards')) else []


def push(a, note):
    t0, names = time.time(), finished(a.out)
    stage = os.path.join(a.out, 'stage')
    shutil.rmtree(stage, ignore_errors=True); os.makedirs(stage)
    groups = {}
    for n in names:
        groups.setdefault(int(SHARD.fullmatch(n).group(1)) // 100, []).append(n)
    for g, members in groups.items():
        with tarfile.open(os.path.join(stage, f'shards_{g:03d}.tar'), 'w') as tar:
            for n in members:
                tar.add(os.path.join(a.out, 'shards', n), arcname=n)
    for f in glob.glob(os.path.join(a.out, 'progress_w*.jsonl')) + glob.glob(os.path.join(a.out, 'skipped_w*.jsonl')) + [os.path.join(a.out, e) for e in EXTRA]:
        if os.path.exists(f):
            shutil.copy(f, stage)
    json.dump(dict(time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), shards=len(names), note=note,
                   groups={f'shards_{g:03d}.tar': len(m) for g, m in groups.items()}), open(os.path.join(stage, 'manifest.json'), 'w'), indent=1)
    json.dump(dict(title='CASMI26 ICEBERG atlas', id=a.dataset, licenses=[dict(name='other')]), open(os.path.join(stage, 'dataset-metadata.json'), 'w'))
    size = sum(os.path.getsize(os.path.join(stage, f)) for f in os.listdir(stage))
    rc, text = kaggle(a.home, 'datasets', 'version', '-p', 'stage', '-m', note, cwd=a.out)
    if rc != 0 and kaggle(a.home, 'datasets', 'status', a.dataset)[0] != 0:          # no such dataset yet (Kaggle answers 403)
        rc, text = kaggle(a.home, 'datasets', 'create', '-p', 'stage', cwd=a.out)
    state, listed = 'not checked', False
    if rc == 0:
        for _ in range(20):
            time.sleep(15)
            state = kaggle(a.home, 'datasets', 'status', a.dataset)[1].strip().splitlines()[-1:]
            state = state[0] if state else ''
            if 'ready' in state:
                break
        listed = 'manifest.json' in kaggle(a.home, 'datasets', 'files', a.dataset)[1]
    rec = dict(t=round(time.time(), 1), shards=len(names), bytes=size, rc=rc, state=state, listed=listed, ok=bool(rc == 0 and listed),
               seconds=round(time.time() - t0, 1), note=note, output=text[-300:])
    open(os.path.join(a.out, 'sync.jsonl'), 'a').write(json.dumps(rec) + '\n')
    print(time.strftime('%H:%M:%S'), 'push', 'OK' if rec['ok'] else 'FAILED', f"{len(names)} shards, {size / 1e6:.1f} MB, {rec['seconds']} s", '' if rec['ok'] else text[-300:], flush=True)
    return rec['ok'], len(names)


def restore(a):
    dl = os.path.join(a.out, 'restore')
    shutil.rmtree(dl, ignore_errors=True); os.makedirs(dl)
    os.makedirs(os.path.join(a.out, 'shards'), exist_ok=True)
    rc, text = kaggle(a.home, 'datasets', 'download', a.dataset, '-p', dl, '--unzip')
    if rc != 0:
        print('nothing restored:', text[-300:]); return 1
    added = 0
    for path in sorted(glob.glob(os.path.join(dl, 'shards_*.tar'))):
        with tarfile.open(path) as tar:
            for m in tar.getmembers():
                target = os.path.join(a.out, 'shards', m.name)
                if m.isfile() and SHARD.fullmatch(m.name) and not os.path.exists(target):
                    with open(target + '.part', 'wb') as f:
                        shutil.copyfileobj(tar.extractfile(m), f)
                    os.replace(target + '.part', target); added += 1
    for root, _, files in os.walk(dl):                       # Kaggle unpacks uploaded tar files into folders
        for n in files:
            target = os.path.join(a.out, 'shards', n)
            if SHARD.fullmatch(n) and not os.path.exists(target):
                shutil.copy(os.path.join(root, n), target + '.part')
                os.replace(target + '.part', target); added += 1
    for f in glob.glob(os.path.join(dl, 'progress_w*.jsonl')) + glob.glob(os.path.join(dl, 'skipped_w*.jsonl')):
        if not os.path.exists(os.path.join(a.out, os.path.basename(f))):
            shutil.copy(f, a.out)
    shutil.rmtree(dl, ignore_errors=True)
    print(f'restored {added} shards from {a.dataset}; {len(finished(a.out))} shards present')
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['push', 'restore']); ap.add_argument('--out', required=True); ap.add_argument('--dataset', required=True)
    ap.add_argument('--home', required=True); ap.add_argument('--every', type=float, default=0.0); ap.add_argument('--until', type=float, default=0.0)
    ap.add_argument('--note', default='')
    a = ap.parse_args()
    a.out, a.home = os.path.abspath(a.out), os.path.abspath(a.home)
    if a.mode == 'restore':
        return restore(a)
    if not a.every:
        return 0 if push(a, a.note or f'{len(finished(a.out))} shards')[0] else 1
    last = -1
    while time.time() < a.until:
        n = len(finished(a.out))
        if n != last:
            ok, pushed = push(a, f'{n} shards')
            last = pushed if ok else last
        wake = min(time.time() + a.every, a.until)
        while time.time() < wake:
            time.sleep(10)
    return 0


if __name__ == '__main__':
    sys.exit(main())
