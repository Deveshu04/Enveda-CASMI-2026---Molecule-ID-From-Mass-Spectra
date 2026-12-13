"""Provenance: original.

Tests of src/casmi_research/rejudge/sim_shards.py: python tests/rejudge/test_sim_shards.py

run_parallel is driven with FAKE, a stand-in for ice_runner.py / gl_runner.py with their CLI and output contract (all-null
out.json first, rewritten after every molecule, out.json.meta.json at the end, budget checked between molecules). A molecule's
`fake` field sets its behaviour: sleep seconds before scoring, crash (exit 3 without meta). The candidate 'X' is never scored.
"""
import base64, unittest, functools, inspect, json, os, re, shutil, signal, subprocess, sys, tempfile, time
from pathlib import Path
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PKG = os.path.join(REPO, 'src', 'casmi_research')
REJUDGE = os.path.join(PKG, 'rejudge')
sys.path.insert(0, REJUDGE)
import sim_shards
from sim_shards import merge, run_parallel, runner, runner_site, split

FAKE = r'''import json, os, sys, time
t0 = time.time()
runner, pkg, inp, out = sys.argv[:4]
rest = sys.argv[4:]
budget = float(rest[rest.index('--budget') + 1])
side = out + '.run.json'
rec = dict(argv=sys.argv, cuda=os.environ.get('CUDA_VISIBLE_DEVICES'), start=t0)
json.dump(rec, open(side, 'w'))
with open(os.path.join(os.path.dirname(out), 'launches.txt'), 'a') as f:
    f.write(os.path.basename(out) + '\n')
mols = json.load(open(inp))
res = {str(m['mid']): {c: None for c in m['cands']} for m in mols}


def write(path, obj):
    tmp = f'{path}.tmp{os.getpid()}'
    json.dump(obj, open(tmp, 'w'))
    os.replace(tmp, path)


write(out, res)
status = 'ok'
for m in mols:
    if budget > 0 and time.time() - t0 > budget:
        status = 'budget'
        break
    fk = m.get('fake', {})
    end = time.time() + fk.get('sleep', 0)
    while time.time() < end:
        open(out + '.beat', 'w').write(repr(time.time()))
        time.sleep(0.05)
    if fk.get('crash'):
        os._exit(3)
    if m['spectra']:
        res[str(m['mid'])].update({c: None if c == 'X' else 0.5 for c in m['cands']})
    write(out, res)
rec['end'] = time.time()
json.dump(rec, open(side, 'w'))
write(out + '.meta.json', dict(status=status, n_mols=len(mols), n_pred=len(mols), pred_per_s=1.0, max_mem_gb=0.1, t_load=0.0,
                               seconds=round(time.time() - t0, 3)))
'''
EXTRA = ['--threads', '2', '--chunk-jobs', '1500']


def write(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f)


def mol(mid, cands=('C', 'N'), spectra=1, **fake):
    return dict(mid=mid, cands=list(cands), spectra=[{'mz': [1.0], 'it': [1.0]}] * spectra, fake=fake)


def fake_runner(tmp):
    path = tmp / 'fake_runner.py'
    path.write_text(FAKE)
    return str(path)


def runs(workdir):
    return {p.name[:-len('.json.run.json')]: json.loads(p.read_text()) for p in Path(workdir).glob('*.json.run.json')}


def launches(workdir):
    return (Path(workdir) / 'launches.txt').read_text().split()


def quiet(*a):
    pass


class LateDeath(subprocess.Popen):
    """A runner process that ends only DELAY seconds after the first kill() or terminate(), as a CUDA process tearing down
    may (a real SIGKILL cannot be ignored); its log handle is kept to check that it was closed."""
    DELAY = 3.0
    made = []

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.log_fh, self.asked = k.get('stdout'), None
        LateDeath.made.append(self)

    def kill(self):
        self.asked = self.asked or time.time()
        if time.time() - self.asked >= self.DELAY:
            super().kill()

    terminate = kill


class SlowToDie:
    """run_parallel's processes become LateDeath and STOP_KILL_S 0.5 s; on exit both are restored and the processes killed."""

    def __enter__(self):
        self.saved = subprocess.Popen, sim_shards.STOP_KILL_S
        LateDeath.made = []
        subprocess.Popen, sim_shards.STOP_KILL_S = LateDeath, 0.5

    def __exit__(self, *exc):
        subprocess.Popen, sim_shards.STOP_KILL_S = self.saved
        for p in LateDeath.made:
            super(LateDeath, p).kill()
            p.wait()


def frozen_pipeline():
    """Source of the frozen pipeline notebook pinned in the 0.509 base (FROZEN_B64 of ref/c11), cells joined."""
    path = os.path.join(REPO, 'ref', 'c11', 'casmi-e068-keep1f-e180x.ipynb')
    if not os.path.exists(path):
        raise unittest.SkipTest('community pipeline C11 not pulled into ref/c11')
    nb = json.load(open(path, encoding='utf-8'))
    code = next(''.join(c['source']) for c in nb['cells'] if "FROZEN_B64 = '" in ''.join(c['source']))
    frozen = json.loads(base64.b64decode(re.search(r"^FROZEN_B64 = '([A-Za-z0-9+/=]+)'", code, re.M).group(1)))
    return '\n'.join(''.join(c['source']) for c in frozen['cells'])


def remove_view(view):
    for e in os.listdir(view):
        p = os.path.join(view, e)
        try:
            os.unlink(p)
        except OSError:
            os.rmdir(p)
    os.rmdir(view)


def test_runner_arguments_are_the_notebooks():
    a = 'V4G'
    ice, ice_pkg, extra = runner('ice', a)
    assert (ice, ice_pkg) == (os.path.join(a, 'casmi26-iceberg', 'ice_runner.py'), os.path.join(a, 'casmi26-iceberg'))
    assert extra == ['--threads', '2', '--chunk-jobs', '1500'] and runner('ice', a, any_rdkit=True)[2] == extra + ['--any-rdkit']
    gl, gl_pkg, gl_extra = runner('gl', a)
    assert (gl, gl_pkg) == (os.path.join(a, 'casmi26-glacier', 'gl_runner.py'), os.path.join(a, 'casmi26-glacier'))
    assert gl_extra == extra + ['--wheels', os.path.join(a, 'casmi26-iceberg', 'wheels'), '--any-rdkit'] == runner('gl', a, any_rdkit=True)[2]
    pcsim = open(os.path.join(PKG, 'isomers', 'cells', 'pubchem_isomers.py'), encoding='utf-8').read()
    assert "'--site', site, " + ', '.join(map(repr, extra)) + ']' in pcsim
    assert "wheels=os.path.join(ICE_PKG, 'wheels'), extra_args=['--any-rdkit'])" in frozen_pipeline()
    try:
        runner('cssm', a)
    except ValueError:
        return
    raise AssertionError('unknown simulator accepted')


def test_runner_site_view_leaves_the_shared_site_alone(tmp):
    wheels, site = tmp / 'wheels', tmp / 'site'
    wheels.mkdir()
    for w in ('b.whl.ice', 'a.whl.ice', 'c.whl', 'notes.txt'):
        (wheels / w).write_text('')
    want = 'a.whl.ice\nb.whl.ice\nc.whl'
    (site / 'rdkit').mkdir(parents=True); (site / '.wheels').mkdir(); (site / 'x.py').write_text('X = 1')
    assert runner_site('none', str(wheels)) == runner_site('NONE', str(wheels)) == 'none'
    try:
        runner_site(str(site), str(wheels))
    except RuntimeError:
        pass
    else:
        raise AssertionError('a site without a marker was accepted')
    (site / '.ice_site_ok').write_text(want)
    assert runner_site(str(site), str(wheels)) == str(site)
    (site / '.ice_site_ok').write_text('other wheels')
    view = runner_site(str(site), str(wheels))
    try:
        assert view != str(site) and sorted(os.listdir(view)) == ['.ice_site_ok', 'rdkit', 'x.py']
        assert open(os.path.join(view, '.ice_site_ok')).read() == want and (site / '.ice_site_ok').read_text() == 'other wheels'
        assert os.path.samefile(os.path.join(view, 'rdkit'), site / 'rdkit') and open(os.path.join(view, 'x.py')).read() == 'X = 1'
    finally:
        remove_view(view)
    assert sorted(os.listdir(site)) == ['.ice_site_ok', '.wheels', 'rdkit', 'x.py']


def test_split_balances_and_keeps_molecules_whole():
    items = [{'mid': f'm{i}', 'cands': ['C'] * (i + 1), 'spectra': [{}]} for i in range(10)]
    parts = split(items, 3)
    assert sorted(m['mid'] for p in parts for m in p) == sorted(m['mid'] for m in items)
    loads = [sum(len(m['cands']) for m in p) for p in parts]
    assert max(loads) - min(loads) <= 10


def test_split_weights_by_spectra_keeps_input_order_and_drops_empty_shards():
    items = [mol('a', 'C' * 10, 1), mol('b', 'C' * 2, 6), mol('c', 'C' * 3, 0), mol('d', 'C' * 5, 2), mol('e', 'C', 1)]
    parts = split(items, 2)
    assert [[m['mid'] for m in p] for p in parts] == [['b', 'c', 'e'], ['a', 'd']]
    assert split(items, 2) == parts
    assert [[m['mid'] for m in p] for p in split(items[:2], 5)] == [['b'], ['a']] and split([], 3) == []


def test_no_shard_or_no_process_is_an_error(tmp):
    for call in (lambda: split([mol('a')], 0),
                 lambda: run_parallel(fake_runner(tmp), 'PKG', 'SITE', [[mol('a')]], 0, 'cpu', 60, EXTRA, workdir=str(tmp / 'w'), log=quiet)):
        try:
            call()
        except ValueError:
            continue
        raise AssertionError('accepted')


def test_merge_keeps_nulls_and_rejects_duplicates(tmp):
    write(tmp / 'a.json', {'m1': {'C': 0.1}}); write(tmp / 'b.json', {'m2': {'N': None}})
    assert merge([tmp / 'a.json', tmp / 'b.json']) == {'m1': {'C': 0.1}, 'm2': {'N': None}}
    write(tmp / 'c.json', {'m3': {'O': 0.2}, 'm1': {'C': 0.3}})
    try:
        merge([tmp / 'a.json', tmp / 'b.json', tmp / 'c.json'])
    except ValueError as e:
        assert 'm1' in str(e)
    else:
        raise AssertionError('a molecule in two shard outputs was merged')
    assert merge([]) == {}


def test_run_parallel_runs_every_shard_with_the_runner_cli(tmp):
    items = [mol('m0', ('C', 'X'), sleep=0.3), mol('m1', sleep=0.3), mol('m2', spectra=0), mol('m3', sleep=0.3), mol('m4', ('O',))]
    shards = split(items, 3)
    work = tmp / 'w'
    paths = run_parallel(fake_runner(tmp), 'PKG', 'SITE', shards, 2, 'cuda:0,1', 60, EXTRA, workdir=str(work), min_start_s=0, poll_s=0.05,
                         log=quiet)
    assert paths == [str(work / f's{k:05d}.json') for k in range(3)]
    assert merge(paths) == {'m0': {'C': 0.5, 'X': None}, 'm1': {'C': 0.5, 'N': 0.5}, 'm2': {'C': None, 'N': None}, 'm3': {'C': 0.5, 'N': 0.5},
                            'm4': {'O': 0.5}}
    rs = runs(work)
    assert sorted(rs) == ['s00000', 's00001', 's00002']
    for k, r in rs.items():
        a = r['argv']
        assert a[1] == 'PKG' and a[2].endswith(f'{k}.in.json') and a[3] == str(work / f'{k}.json')
        assert a[4:6] == ['--device', 'cuda'] and a[6] == '--budget' and 50 < float(a[7]) <= 60 and a[8:10] == ['--site', 'SITE']
        assert a[10:] == EXTRA
    assert {r['cuda'] for r in rs.values()} == {'0', '1'}
    spans = sorted((r['start'], r['end']) for r in rs.values())
    assert max(sum(s <= t < e for s, e in spans) for t, _ in spans) <= 2
    assert not any(os.path.exists(r['argv'][2]) for r in rs.values())


def test_run_parallel_deadline_kills_skips_and_keeps_partial_scores(tmp):
    shards = [[mol('ok'), mol('slow', sleep=30), mol('after')], [mol('late')]]
    work = tmp / 'w'
    t0 = time.time()
    paths = run_parallel(fake_runner(tmp), 'PKG', 'SITE', shards, 1, 'cpu', 1.5, EXTRA, workdir=str(work), grace_s=0.5, min_start_s=1.0,
                         poll_s=0.05, log=quiet)
    assert time.time() - t0 < 10
    assert paths == [str(work / 's00000.json')]
    assert merge(paths) == {'ok': {'C': 0.5, 'N': 0.5}, 'slow': {'C': None, 'N': None}, 'after': {'C': None, 'N': None}}
    assert not (work / 's00000.json.meta.json').exists() and launches(work) == ['s00000.json']
    assert runs(work)['s00000']['argv'][4:6] == ['--device', 'cpu']


def test_run_parallel_restart_reruns_only_unfinished_shards_and_ignores_foreign_outputs(tmp):
    runner, work = fake_runner(tmp), tmp / 'w'
    items = [mol(f'm{i}') for i in range(4)]
    shards = split(items, 2)
    run_parallel(runner, 'PKG', 'SITE', shards, 2, 'cpu', 60, EXTRA, workdir=str(work), min_start_s=0, poll_s=0.05, log=quiet)
    assert sorted(launches(work)) == ['s00000.json', 's00001.json']
    meta = work / 's00001.json.meta.json'
    write(meta, dict(json.loads(meta.read_text()), status='budget'))
    paths = run_parallel(runner, 'PKG', 'SITE', shards, 2, 'cpu', 60, EXTRA, workdir=str(work), min_start_s=0, poll_s=0.05, log=quiet)
    assert launches(work)[2:] == ['s00001.json'] and len(merge(paths)) == 4
    paths = run_parallel(runner, 'PKG', 'SITE', split(items, 3), 3, 'cpu', 0.5, EXTRA, workdir=str(work), min_start_s=1.0, poll_s=0.05,
                         log=quiet)
    assert paths == [] and len(launches(work)) == 3


def test_run_parallel_crash_keeps_partial_and_stop_ends_early(tmp):
    runner = fake_runner(tmp)
    shards = [[mol('a'), mol('b', crash=True), mol('c')], [mol('d')]]
    paths = run_parallel(runner, 'PKG', 'SITE', shards, 2, 'cpu', 60, EXTRA, workdir=str(tmp / 'w1'), min_start_s=0, poll_s=0.05, log=quiet)
    assert merge(paths) == {'a': {'C': 0.5, 'N': 0.5}, 'b': {'C': None, 'N': None}, 'c': {'C': None, 'N': None}, 'd': {'C': 0.5, 'N': 0.5}}
    t0 = time.time()
    paths = run_parallel(runner, 'PKG', 'SITE', [[mol('s', sleep=30)], [mol('t')]], 1, 'cpu', 60, EXTRA, workdir=str(tmp / 'w2'),
                         stop=lambda: time.time() > t0 + 1.0, min_start_s=0, poll_s=0.05, log=quiet)
    assert time.time() - t0 < 10 and merge(paths) == {'s': {'C': None, 'N': None}} and launches(tmp / 'w2') == ['s00000.json']


def test_run_parallel_kills_its_processes_when_it_fails(tmp):
    runner, work = fake_runner(tmp), tmp / 'w'
    beat = work / 's00000.json.beat'
    t0 = time.time()

    def stop():
        if beat.exists():
            raise RuntimeError('boom')
        assert time.time() < t0 + 20, 'the runner never started'
        return False
    try:
        run_parallel(runner, 'PKG', 'SITE', [[mol('s', sleep=30)]], 1, 'cpu', 60, EXTRA, workdir=str(work), stop=stop, min_start_s=0, poll_s=0.05,
                     log=quiet)
    except RuntimeError as e:
        assert str(e) == 'boom'
    else:
        raise AssertionError('the error was swallowed')
    assert time.time() - t0 < 10
    time.sleep(0.2)
    before = beat.read_text()
    time.sleep(0.6)
    assert beat.read_text() == before


def test_run_parallel_failure_keeps_its_error_when_a_process_is_slow_to_die(tmp):
    work = tmp / 'w'
    beat = work / 's00000.json.beat'

    def stop():
        if beat.exists():
            raise RuntimeError('boom')
        return False
    with SlowToDie():
        try:
            run_parallel(fake_runner(tmp), 'PKG', 'SITE', [[mol('s', sleep=30)]], 1, 'cpu', 60, EXTRA, workdir=str(work), stop=stop, min_start_s=0,
                         poll_s=0.05, log=quiet)
        except RuntimeError as e:
            assert str(e) == 'boom'
        else:
            raise AssertionError('the error was swallowed')
        assert [p.log_fh.closed for p in LateDeath.made] == [True]


def test_job_writes_nulls_when_a_killed_runner_is_slow_to_die(tmp):
    import sim_job
    pkg = tmp / 'assets' / 'casmi26-iceberg'
    pkg.mkdir(parents=True)
    (pkg / 'ice_runner.py').write_text(FAKE)
    write(tmp / 'items.json', [mol('ok'), mol('slow', sleep=30), mol('late')])
    saved = sim_shards.run_parallel, os.environ.get('JOB_DEADLINE'), signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT), sim_job.say
    sim_shards.run_parallel = functools.partial(saved[0], grace_s=0.3, min_start_s=0.5, poll_s=0.05)
    sim_job.say = quiet
    os.environ['JOB_DEADLINE'] = repr(time.time() + 3)
    t0 = time.time()
    try:
        with SlowToDie():
            rc = sim_job.main(['--sim', 'ice', '--items', str(tmp / 'items.json'), '--assets', str(tmp / 'assets'), '--site', 'none',
                               '--out', str(tmp / 'out'), '--procs', '1', '--shards-per-proc', '2', '--device', 'cpu', '--margin-s', '0'])
            assert [p.poll() is None for p in LateDeath.made] == [False, True]
    finally:
        sim_shards.run_parallel = saved[0]
        os.environ.pop('JOB_DEADLINE') if saved[1] is None else os.environ.__setitem__('JOB_DEADLINE', saved[1])
        signal.signal(signal.SIGTERM, saved[2]); signal.signal(signal.SIGINT, saved[3])
        sim_job.say = saved[4]
    assert rc == 0 and time.time() - t0 < 15
    assert json.load(open(tmp / 'out' / 'ice.json')) == {'ok': {'C': 0.5, 'N': 0.5}, 'slow': {'C': None, 'N': None}, 'late': {'C': 0.5, 'N': 0.5}}
    res = json.load(open(tmp / 'out' / 'RESULT.json'))
    assert res['pass'] is False and res['scored'] == 4 and res['shard_status'] == {'ok': 1, 'no meta': 1} and res['stopped_by'] == 'deadline'


if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    for f in tests:
        if inspect.signature(f).parameters:
            tmp = Path(tempfile.mkdtemp(prefix='test_sim_shards_'))
            try:
                f(tmp)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        else:
            f()
    print(f'{len(tests)} passed')
