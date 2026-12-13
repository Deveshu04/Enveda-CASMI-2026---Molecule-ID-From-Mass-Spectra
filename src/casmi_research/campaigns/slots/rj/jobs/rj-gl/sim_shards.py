"""Provenance: original.

Simulator work in shards for the isomer re-judge (docs/05-isomer-rejudge-ranker.md Tasks 4 and 8): the A100 jobs rj-ice and
rj-gl and the notebook cell run ICEBERG (casmi26-iceberg/ice_runner.py) and GLACIER (casmi26-glacier/gl_runner.py) through
these functions, so both sides run the runners alike. Standard library only.

Items are the runners' input, [{mid, cands: [smiles], spectra: [...]}] (fuse.build_ice_input); a runner's output is
{mid: {smiles: similarity | null}}, null for a candidate it did not score.

- runner(sim, assets): the runner, its package and the extra arguments, the same for the jobs and the cell.
- runner_site(site, wheels): the --site to pass, without ever writing into a shared site.
- split(items, n): whole molecules into at most n non-empty shards, balanced by len(cands) x len(spectra): heaviest first onto
  the lightest shard (ties: the earlier molecule, the lower shard), each shard in input order.
- run_parallel(...): every shard through the runner's own CLI, at most `procs` processes at a time (see its docstring).
- merge(paths): the outputs as one dict; ValueError for a molecule present in two of them.
"""
import glob, heapq, json, os, shutil, subprocess, sys, tempfile, time

HEARTBEAT_S = 600
STOP_KILL_S = 30
RUNNER_ARGS = ['--threads', '2', '--chunk-jobs', '1500']


def runner(sim, assets, any_rdkit=False):
    """(runner path, package folder, extra arguments) of simulator `sim`, 'ice' or 'gl', in `assets`, the folder of
    dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets whose casmi26-iceberg and casmi26-glacier the pipeline mounts:
      ice: <assets>/casmi26-iceberg/ice_runner.py, extra --threads 2 --chunk-jobs 1500 (src/casmi_research/isomers/cells/pubchem_isomers.py), plus --any-rdkit
           only when any_rdkit (local tests without RDKit 2025.03);
      gl:  <assets>/casmi26-glacier/gl_runner.py, extra --threads 2 --chunk-jobs 1500 --wheels <assets>/casmi26-iceberg/wheels
           --any-rdkit (--wheels and --any-rdkit as the frozen pipeline's gl_fuse.run_gl call).
    The chunk size sets GLACIER's batches and so moves its values by about 1e-3: keep it the same on both sides."""
    ice = os.path.join(assets, 'casmi26-iceberg')
    if sim == 'ice':
        return os.path.join(ice, 'ice_runner.py'), ice, RUNNER_ARGS + (['--any-rdkit'] if any_rdkit else [])
    if sim == 'gl':
        gl = os.path.join(assets, 'casmi26-glacier')
        return os.path.join(gl, 'gl_runner.py'), gl, RUNNER_ARGS + ['--wheels', os.path.join(ice, 'wheels'), '--any-rdkit']
    raise ValueError(f'simulator {sim!r}: ice or gl')


def runner_site(site, wheels):
    """The --site for both runners, given a ready simulator site and the casmi26-iceberg wheels folder `wheels`.

    A runner (install_site) installs the wheels of `wheels` into --site with pip unless the site's marker .ice_site_ok lists
    exactly those wheels (sorted *.whl.ice and *.whl names, one per line). So:
    - 'none' (any case) gives 'none': the runner then uses the current environment.
    - A site whose marker already lists them is returned as it is. Examples: one the runner installed itself
      (ice_runner.install_site(pkg, site, log), as src/casmi_research/isomers/cells/pubchem_isomers.py prepares a site in the notebook), or the pipeline's
      /kaggle/working/ice_site after its _claw_preseed_site.
    - Otherwise a private view of it is returned: a new temporary folder of links to the site's entries (without its marker and
      .wheels) with the marker those wheels give, as _claw_preseed_site writes it. The A100 campaign's {SITE} is such a case: it
      holds the same versions, but with RDKit built for the machine's Python, and other jobs share it. Nothing is written into
      `site` itself, and the view is never deleted.
    RuntimeError when `site` has no marker (not ready: install it first)."""
    if site.lower() == 'none':
        return 'none'
    want = '\n'.join(os.path.basename(w) for w in sorted(glob.glob(os.path.join(wheels, '*.whl.ice')) + glob.glob(os.path.join(wheels, '*.whl'))))
    mark = os.path.join(site, '.ice_site_ok')
    if not os.path.exists(mark):
        raise RuntimeError(f'{site} is not a ready simulator site (no .ice_site_ok)')
    with open(mark) as f:
        if f.read() == want:
            return site
    view = tempfile.mkdtemp(prefix='sim_site_')
    for e in os.listdir(site):
        if e not in ('.ice_site_ok', '.wheels'):
            os.symlink(os.path.join(site, e), os.path.join(view, e))
    with open(os.path.join(view, '.ice_site_ok'), 'w') as f:
        f.write(want)
    return view


def split(items, n):
    if n < 1:
        raise ValueError(f'n = {n}: at least one shard')
    w = [len(m.get('cands') or []) * len(m.get('spectra') or []) for m in items]
    heap = [(0, k) for k in range(min(n, len(items)))]
    parts = [[] for _ in heap]
    for i in sorted(range(len(items)), key=lambda i: -w[i]):
        load, k = heapq.heappop(heap)
        parts[k].append(i)
        heapq.heappush(heap, (load + w[i], k))
    return [[items[i] for i in sorted(p)] for p in parts if p]


def merge(paths):
    out = {}
    for p in paths:
        with open(p) as f:
            part = json.load(f)
        dup = sorted(set(part) & set(out))
        if dup:
            raise ValueError(f'{p}: {len(dup)} molecules already in an earlier shard output, e.g. {dup[:3]}')
        out.update(part)
    return out


def _read(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _summary(meta):
    keys = ('status', 'n_mols', 'n_mols_scored', 'n_cands', 'n_scored', 'n_pred', 'n_pred_fail', 'pred_per_s', 't_load', 'max_mem_gb', 'seconds')
    return {k: meta[k] for k in keys if k in meta} if meta else 'no meta'


def run_parallel(runner, pkg, site, shards, procs, device, budget_s, extra, workdir=None, stop=None, grace_s=120.0, min_start_s=60.0,
                 poll_s=2.0, log=print):
    """Runs shard k as `<python> <runner> <pkg> <in.json> <workdir>/s<k>.json --device D --budget S --site <site> <extra...>`
    (k with 5 digits; the runner adds s<k>.json.meta.json; its stdout and stderr go to s<k>.log), at most `procs` at a time, in shard
    order, and returns the output paths, in shard order, of the shards whose output holds exactly their molecules: finished,
    stopped by their budget, killed, or crashed after the runner's first write (it writes all-null output before any work).

    device: 'cpu' or 'cuda' (passed as --device; processes inherit CUDA_VISIBLE_DEVICES), or 'cuda:<i>,<j>,...' (--device cuda,
    and process slot s, 0 <= s < procs, gets CUDA_VISIBLE_DEVICES = the (s mod count)-th id).
    budget_s: everything ends within budget_s seconds of the call (float('inf'): no limit). A process starts only with at least
    max(min_start_s, 1) seconds left and gets --budget = the seconds left (0, the runners' "none", when there is no limit); one
    still running grace_s after the end is killed. A killed process is killed again and re-checked at every poll, never waited
    for; one still running STOP_KILL_S after its kill is left behind (logged), so a process slow to die never blocks or fails
    the call. Shards never started are left out: their molecules get no score.
    workdir: kept across calls (a new temporary folder when None). A shard whose meta says status 'ok' and whose output holds
    exactly its molecules is not run again, so a call with the same workdir and shards continues an earlier one. Inputs go to a
    temporary folder removed at the end.
    stop(): polled every poll_s seconds; once true, nothing new starts and running processes get terminate(), then kill()
    STOP_KILL_S seconds later. An exception here, in stop or in log kills the processes, waits at most STOP_KILL_S for each,
    closes their logs and propagates (itself, never a timeout of that wait).
    log(line): one line per shard start and end (the runner's meta) and every HEARTBEAT_S seconds.
    """
    if procs < 1:
        raise ValueError(f'procs = {procs}: at least one process')
    t0 = time.time()
    t_end = t0 + budget_s
    kind, ids = ('cuda', device[len('cuda:'):].split(',')) if device.startswith('cuda:') else (device, [None])
    work = os.path.abspath(workdir) if workdir else tempfile.mkdtemp(prefix='sim_out_')
    os.makedirs(work, exist_ok=True)
    n = len(shards)
    out = [os.path.join(work, f's{k:05d}.json') for k in range(n)]
    mids = [{str(m['mid']) for m in s} for s in shards]

    def holds(k):
        o = _read(out[k])
        return isinstance(o, dict) and set(o) == mids[k]

    done = [k for k in range(n) if (_read(out[k] + '.meta.json') or {}).get('status') == 'ok' and holds(k)]
    todo = [k for k in range(n) if k not in done and shards[k]]
    log(f'{n} shards ({sum(map(len, shards))} molecules): {len(done)} finished earlier, {len(todo)} to run, {procs} at a time on {device}; '
        f'runner {runner}; budget {budget_s:.0f} s')
    tmp = tempfile.mkdtemp(prefix='sim_in_')
    running, killed, free, stopping, beat = {}, {}, list(range(procs)), None, t0
    try:
        while todo or running:
            now = time.time()
            if stopping is None and stop is not None and stop():
                stopping = now
                log(f'stop: {len(running)} runners terminated, {len(todo)} shards not started')
                todo = []
                for _, p, _, _ in running.values():
                    p.terminate()
            for slot in sorted(running):
                k, p, ts, fh = running[slot]
                if p.poll() is None and (now > t_end + grace_s or (stopping is not None and now > stopping + STOP_KILL_S)):
                    if slot not in killed:
                        killed[slot] = now
                        log(f'shard {k + 1}/{n} killed after {now - ts:.0f} s')
                    p.kill()
                behind = p.poll() is None and slot in killed and now > killed[slot] + STOP_KILL_S
                if p.poll() is not None or behind:
                    fh.close()
                    del running[slot]
                    killed.pop(slot, None)
                    free.append(slot)
                    log(f'shard {k + 1}/{n} ' + (f'left behind (still running {STOP_KILL_S:g} s after its kill)' if behind else f'ended: exit {p.returncode}')
                        + f', {time.time() - ts:.0f} s after its start; {_summary(_read(out[k] + ".meta.json"))}')
            free.sort()
            while todo and free and stopping is None:
                left = t_end - time.time()
                if left < max(min_start_s, 1.0):
                    log(f'{len(todo)} shards not started: {max(left, 0):.0f} s left')
                    todo = []
                    break
                k, slot = todo.pop(0), free.pop(0)
                inp = os.path.join(tmp, f's{k:05d}.in.json')
                with open(inp, 'w') as f:
                    json.dump(shards[k], f)
                if os.path.exists(out[k] + '.meta.json'):
                    os.remove(out[k] + '.meta.json')
                env = dict(os.environ)
                gpu = ids[slot % len(ids)]
                if gpu is not None:
                    env['CUDA_VISIBLE_DEVICES'] = gpu
                cmd = [sys.executable, runner, pkg, inp, out[k], '--device', kind, '--budget', '0' if left == float('inf') else f'{left:.1f}',
                       '--site', site] + list(extra)
                fh = open(os.path.join(work, f's{k:05d}.log'), 'w')
                running[slot] = (k, subprocess.Popen(cmd, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT),
                                 time.time(), fh)
                log(f'shard {k + 1}/{n} started: {len(shards[k])} molecules, slot {slot}' + (f' (GPU {gpu})' if gpu is not None else '')
                    + f', budget {left:.0f} s')
            if time.time() - beat >= HEARTBEAT_S:
                beat = time.time()
                log(f'{(beat - t0) / 60:.0f} min: shards running {sorted(k + 1 for k, *_ in running.values())}, {len(todo)} waiting')
            if todo or running:
                time.sleep(poll_s)
    except BaseException:
        for _, p, _, _ in running.values():
            try:
                p.kill()
            except OSError:
                pass
        for _, p, _, fh in running.values():
            try:
                p.wait(STOP_KILL_S)
            except subprocess.TimeoutExpired:
                pass
            finally:
                fh.close()
        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return [out[k] for k in range(n) if shards[k] and holds(k)]
