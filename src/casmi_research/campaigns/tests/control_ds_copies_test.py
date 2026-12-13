"""Provenance: original.

Test of the stale-copy refusal in control_ds.py `add --job` (module_copies.py): a job folder holding a copy of an
src/casmi_research/rejudge/ module that differs from its source is refused with both paths named, before any Kaggle call or staging
folder; an identical copy passes the check and reaches the download of the control dataset (a stand-in Kaggle CLI that
fails). Windows or Linux; writes only under the work directory.

    python src/casmi_research/campaigns/tests/control_ds_copies_test.py [workdir]
"""
import json, os, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CAMP = os.path.dirname(HERE)
sys.path.insert(0, CAMP)
import control_ds, module_copies

W = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix='control-ds-copies-'))
shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
SOURCE = os.path.join(module_copies.SOURCES, 'rejudge_features.py')
SLUG = 'me/control-test'
RESULTS = []
CALLS = []


def check(name, ok, detail=''):
    RESULTS.append(bool(ok))
    print(('PASS ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail else ''), flush=True)


def job(name, copy):
    d = os.path.join(W, 'jobs', name)
    os.makedirs(d)
    json.dump(dict(name=name, kind='cpu', cores=1, needs=[], inputs=[], upload=None, upload_every_min=0, priority=0, cmd=['python', 'check.py']),
              open(os.path.join(d, 'job.json'), 'w'))
    open(os.path.join(d, 'check.py'), 'w').write("print('ok')\n")
    open(os.path.join(d, 'rejudge_features.py'), 'wb').write(copy)
    return d


def fake_kg(*a, cwd=None):
    CALLS.append(list(a))
    return 1, 'stand-in Kaggle CLI: no such dataset'


def add(d):
    del CALLS[:]
    shutil.rmtree(os.path.join(W, 'runs'), ignore_errors=True)
    sys.argv = ['control_ds.py', SLUG, 'add', '--job', d]
    try:
        control_ds.main()
        return 0
    except SystemExit as e:
        return e.code


os.chdir(W)
control_ds.kg = fake_kg
good_bytes = open(SOURCE, 'rb').read()
stage_root = os.path.join(W, 'runs', 'control-ds')

bad = job('copies-test-bad', good_bytes + b'# stale\n')
code = add(bad)
staged = os.listdir(stage_root) if os.path.isdir(stage_root) else []
check('add --job refuses a differing copy, naming both paths', isinstance(code, str) and code.startswith('NOT BUILT')
      and os.path.join(bad, 'rejudge_features.py') in code and SOURCE in code, code)
check('the refusal comes before any Kaggle call and any staging folder', CALLS == [] and staged == [], dict(calls=CALLS, staged=staged))

good = job('copies-test-good', good_bytes)
code = add(good)
check('add --job passes an identical copy and goes on to download the control dataset', isinstance(code, str) and code.startswith(f'download of {SLUG} failed')
      and len(CALLS) == 1 and CALLS[0][:3] == ['datasets', 'download', SLUG], dict(code=code, calls=CALLS))

print(f'{sum(RESULTS)}/{len(RESULTS)} passed; work dir {W}')
sys.exit(0 if all(RESULTS) else 1)
