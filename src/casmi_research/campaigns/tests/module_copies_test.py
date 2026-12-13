"""Provenance: original.

Tests of module_copies.py and of the refusal in build_jobtest.py and build_release.py: a job folder holding a copy of an
src/casmi_research/rejudge/ module that differs from its source is refused with both paths named and nothing built; an identical copy
builds. Windows or Linux; build_release.py (--slot a) writes only under the work directory (--rel there). The case where
build_release.py builds is skipped (SKIP line) when its inputs (src/casmi_research/isomers/atlas/assets/, not in git) are absent, e.g. on Kaggle.

    python src/casmi_research/campaigns/tests/module_copies_test.py [workdir]
"""
import json, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CAMP = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(CAMP)))
sys.path.insert(0, CAMP)
import module_copies

W = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix='copies-test-'))
shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
SOURCE = os.path.join(module_copies.SOURCES, 'rejudge_features.py')
RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append(bool(ok))
    print(('PASS ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail else ''), flush=True)


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'wb').write(data)


def job(root, name, copy):
    d = os.path.join(root, name)
    spec = dict(name=name, kind='cpu', cores=1, needs=[], inputs=[], upload=None, upload_every_min=0, priority=0, cmd=['python', 'check.py'])
    write(os.path.join(d, 'job.json'), json.dumps(spec).encode())
    write(os.path.join(d, 'check.py'), b"print('ok')\n")
    write(os.path.join(d, 'rejudge_features.py'), copy)
    return d


def build(script, *args):
    return subprocess.run([sys.executable, '-X', 'utf8', os.path.join(CAMP, script), *args], cwd=REPO, capture_output=True, text=True)


src, jd = os.path.join(W, 'unit', 'src'), os.path.join(W, 'unit', 'job')
write(os.path.join(src, 'mod.py'), b'A\n'); write(os.path.join(src, 'notes.txt'), b'N\n')
write(os.path.join(jd, 'mod.py'), b'A\n'); write(os.path.join(jd, 'notes.txt'), b'other\n'); write(os.path.join(jd, 'other.py'), b'X\n')
write(os.path.join(jd, '__pycache__', 'mod.py'), b'C\n')
check('identical copy, non-module names and __pycache__ pass', module_copies.stale_copies(jd, src) == [] and module_copies.refusal([jd], src) == '')
write(os.path.join(jd, 'sub', 'mod.py'), b'B\n')
stale = module_copies.stale_copies(jd, src)
check('differing copy in a subfolder found', stale == [(os.path.join(jd, 'sub', 'mod.py'), os.path.join(src, 'mod.py'))], stale)
msg = module_copies.refusal([jd], src)
check('refusal names the copy and the source', msg.startswith('NOT BUILT') and os.path.join(jd, 'sub', 'mod.py') in msg and os.path.join(src, 'mod.py') in msg)

good_bytes = open(SOURCE, 'rb').read()
bad_bytes = good_bytes + b'# stale\n'

good = job(os.path.join(W, 'jt'), 'copies-test-good', good_bytes)
r = build('build_jobtest.py', good, os.path.join(W, 'k_good'), '--minutes', '1', '--cpu', '--no-bundle')
check('build_jobtest builds a job with an identical copy', r.returncode == 0 and os.path.exists(os.path.join(W, 'k_good', 'jobtest.py')), r.stderr[-500:])
bad = job(os.path.join(W, 'jt'), 'copies-test-bad', bad_bytes)
r = build('build_jobtest.py', bad, os.path.join(W, 'k_bad'), '--minutes', '1', '--cpu', '--no-bundle')
check('build_jobtest refuses a differing copy, naming both paths, building nothing',
      r.returncode != 0 and os.path.join(bad, 'rejudge_features.py') in r.stderr and SOURCE in r.stderr and not os.path.exists(os.path.join(W, 'k_bad')),
      r.stderr[-500:])

os.makedirs(os.path.join(W, 'ship'))
job(os.path.join(W, 'jobs_bad'), 'copies-test-bad', bad_bytes)
r = build('build_release.py', '--slot', 'a', '--rel', os.path.join(W, 'rel_bad'), '--jobs', os.path.join(W, 'jobs_bad'), '--ship', os.path.join(W, 'ship'))
check('build_release refuses a differing copy, naming both paths, building nothing',
      r.returncode != 0 and os.path.join(W, 'jobs_bad', 'copies-test-bad', 'rejudge_features.py') in r.stderr and SOURCE in r.stderr
      and not os.path.exists(os.path.join(W, 'rel_bad')), r.stderr[-500:])
ASSET = os.path.join(REPO, 'src', 'casmi_research', 'isomers', 'atlas', 'assets', 'casmi26-iceberg.zip')
skipped = []
if os.path.exists(ASSET):
    job(os.path.join(W, 'jobs_good'), 'copies-test-good', good_bytes)
    r = build('build_release.py', '--slot', 'a', '--rel', os.path.join(W, 'rel_good'), '--jobs', os.path.join(W, 'jobs_good'), '--ship', os.path.join(W, 'ship'))
    copied = os.path.join(W, 'rel_good', 'bundle', 'campaign', 'jobs', 'copies-test-good', 'rejudge_features.py')
    check('build_release builds a job with an identical copy', r.returncode == 0 and os.path.exists(copied) and open(copied, 'rb').read() == good_bytes,
          (r.stdout + r.stderr)[-500:])
else:
    skipped.append('build_release builds a job with an identical copy')
    print(f'SKIP build_release builds a job with an identical copy  [no {ASSET}: the release build inputs are not here]', flush=True)

print(f'{sum(RESULTS)}/{len(RESULTS)} passed, {len(skipped)} skipped; work dir {W}')
sys.exit(0 if all(RESULTS) else 1)
