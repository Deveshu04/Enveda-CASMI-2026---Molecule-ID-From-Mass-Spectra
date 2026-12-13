#!/usr/bin/env python
# Provenance: original.
"""Closes a session without needing the notebook: stops the workers, benchmarks, writes the report, saves, zips.

    python atlas_finish.py --root <casmi26_atlas dir> --dataset owner/slug [--at <unix time>] [--kaggle]

Started detached when the workers start, with --at a little after the compute stop time, so the session is sealed
even if the notebook kernel or the browser has gone away. Run without --at it closes the session immediately.
Writes <root>/out/finish.json last; <root>/../casmi26_atlas_results.zip and SESSION_REPORT.md are the hand-download copies.
"""
import argparse, json, os, shutil, signal, subprocess, sys, time, zipfile


def alive(pid):
    try:                                             # a finished child that nobody waited for still exists, as a zombie
        with open(f'/proc/{pid}/stat') as f:
            return f.read().rsplit(')', 1)[1].split()[0] != 'Z'
    except (OSError, IndexError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True); ap.add_argument('--dataset', required=True)
    ap.add_argument('--at', type=float, default=0.0); ap.add_argument('--kaggle', action='store_true')
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    out, site, khome, b, pkg = (os.path.join(root, d) for d in ('out', 'site', 'kaggle_home', 'bundle', 'pkg'))
    while time.time() < a.at:
        time.sleep(5)
    done, lock = os.path.join(out, 'finish.json'), os.path.join(out, 'finish.lock')
    if os.path.exists(done) or (os.path.exists(lock) and time.time() - os.path.getmtime(lock) < 1800):
        return 0
    open(lock, 'w').write(str(os.getpid()))
    run = json.load(open(os.path.join(out, 'run.json')))
    open(os.path.join(out, 'STOP'), 'w').close()
    limit = time.time() + 240
    while any(alive(p) for p in run['workers']) and time.time() < limit:
        time.sleep(5)
    for pid in run['workers'] + [run.get('saver'), run.get('gpu_log')]:
        if pid and alive(pid):
            try:
                os.killpg(pid, signal.SIGTERM)
            except OSError:
                pass
    time.sleep(3)
    env, log = dict(os.environ, PYTHONPATH=site), open(os.path.join(out, 'finish.log'), 'a')
    structures = os.path.join(b, 'structures.csv')

    def step(name, cmd, timeout):
        try:
            r = subprocess.run([sys.executable] + cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            log.write(f'[{name}] exit {r.returncode}\n'); log.flush()
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            log.write(f'[{name}] timeout\n'); log.flush()
            return False

    bench = step('bench', [os.path.join(b, 'atlas_bench.py'), '--pkg', pkg, '--structures', structures, '--shards', os.path.join(out, 'shards'),
                           '--out', os.path.join(out, 'bench_results.json'), os.path.join(b, 'bench_np.json'), os.path.join(b, 'bench_enveda.json')], 1200)
    report = step('report', [os.path.join(b, 'atlas_report.py'), '--out', out, '--structures', structures,
                             '--session-start', str(run['session_start']), '--session-end', str(run['end'])], 300)
    saved = a.kaggle and step('save', [os.path.join(b, 'atlas_sync.py'), 'push', '--out', out, '--dataset', a.dataset, '--home', khome,
                                       '--note', 'end of session'], 1500)
    if a.kaggle and report:          # the report now states the last upload; send it once more with that line
        step('report', [os.path.join(b, 'atlas_report.py'), '--out', out, '--structures', structures,
                        '--session-start', str(run['session_start']), '--session-end', str(run['end'])], 300)
    home0 = os.path.dirname(root)
    results = os.path.join(home0, 'casmi26_atlas_results.zip')
    with zipfile.ZipFile(results + '.part', 'w', zipfile.ZIP_STORED) as z:
        for d, dirs, files in os.walk(out):
            dirs[:] = [x for x in dirs if x not in ('stage', 'restore')]
            for f in files:
                z.write(os.path.join(d, f), os.path.relpath(os.path.join(d, f), out))
    os.replace(results + '.part', results)
    if os.path.exists(os.path.join(out, 'SESSION_REPORT.md')):
        shutil.copy(os.path.join(out, 'SESSION_REPORT.md'), home0)
    json.dump(dict(t=round(time.time(), 1), bench=bench, report=report, saved=bool(saved), results=results,
                   results_mb=round(os.path.getsize(results) / 1e6, 1)), open(done + '.part', 'w'))
    os.replace(done + '.part', done)
    os.remove(lock)
    return 0


if __name__ == '__main__':
    sys.exit(main())
