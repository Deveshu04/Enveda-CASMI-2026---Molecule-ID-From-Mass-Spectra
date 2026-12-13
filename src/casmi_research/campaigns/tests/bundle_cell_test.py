"""Provenance: original.

Test of a slot release notebook's bundle check (build_release.py, cell "Simulator and inputs" up to the simulator site):
the bundle used must be the release's own (its MANIFEST sha256), and a wrong one stops the notebook before the controller
starts. Each case runs that code in a fresh HOME0 with a stand-in Kaggle download:
1. the release's zip uploaded: extracted and verified, nothing downloaded;
2. an older zip of the same name uploaded (default: the Nov 19 slot A zip), Kaggle access: the bundle dataset is downloaded instead;
3. the older zip, no Kaggle access: AssertionError starting with STOP;
4. no zip, the bundle dataset still holding the older bundle: AssertionError starting with STOP;
5. ROOT/bundle left by the older release, the release's zip uploaded: the old folder moved to bundle.old, the zip used.
Windows or Linux; copies and unpacks the zips under the work directory.

    python src/casmi_research/campaigns/tests/bundle_cell_test.py <release dir> [--stale <zip>] [workdir]
"""
import argparse, contextlib, hashlib, io, json, os, shutil, sys, tempfile, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
ap = argparse.ArgumentParser()
ap.add_argument('release'); ap.add_argument('workdir', nargs='?')
ap.add_argument('--stale', default=os.path.join(REPO, 'runs', 'releases', 'session-a', 'casmi26_a100_slot_a.zip'))
A = ap.parse_args()
W = os.path.abspath(A.workdir or tempfile.mkdtemp(prefix='bundle-cell-'))
shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
R = json.load(open(os.path.join(A.release, 'release.json')))
nb = json.load(open(os.path.join(A.release, R['notebook'])))
cell = next(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code' and 'BZIP = os.path.join(HOME0' in ''.join(c['source']))
HEAD = cell[:cell.index('if not os.path.isdir(PKG):')]
GOOD = os.path.join(A.release, R['zip'])
WANT = R['manifest_sha256']
STALE_SHA = hashlib.sha256(zipfile.ZipFile(A.stale).read('MANIFEST.json')).hexdigest()
RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append(bool(ok))
    print(('PASS ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail else ''), flush=True)


def run(case, upload=None, kaggle_ok=True, dataset=GOOD, left=None):
    home = os.path.join(W, case)
    B = os.path.join(home, R['root'], 'bundle')
    os.makedirs(os.path.dirname(B))
    if upload:
        shutil.copy(upload, os.path.join(home, R['zip']))
    if left:
        zipfile.ZipFile(left).extractall(B)
    calls = []

    def kg(*a):
        calls.append(a[:3])
        zipfile.ZipFile(dataset).extractall(a[a.index('-p') + 1])
        return 0, 'downloaded'

    ns = dict(os=os, json=json, hashlib=hashlib, shutil=shutil, zipfile=zipfile, HOME0=home, B=B, BUNDLE_ZIP=R['zip'], BUNDLE_DATASET=R['bundle'],
              SLOT=R['slot'].upper(), ALREADY=False, KAGGLE_OK=kaggle_ok, kg=kg)
    out, error = io.StringIO(), ''
    with contextlib.redirect_stdout(out):
        try:
            exec(HEAD, ns)
        except AssertionError as e:
            error = str(e)
    mf = os.path.join(B, 'MANIFEST.json')
    got = hashlib.sha256(open(mf, 'rb').read()).hexdigest() if os.path.exists(mf) else None
    verified = 'bundle verified' in out.getvalue()
    return dict(error=error[:160], downloads=len(calls), manifest=(got or '')[:16], verified=verified, moved=os.path.isdir(B + '.old'),
                names_older=STALE_SHA[:16] in out.getvalue() + error, printed=out.getvalue().strip()[-200:])


r = run('1-own-zip', upload=GOOD)
check("1 the release's zip: extracted and verified, nothing downloaded", r['verified'] and not r['error'] and r['manifest'] == WANT[:16] and r['downloads'] == 0, r)
r = run('2-older-zip-kaggle', upload=A.stale)
check('2 an older zip of the same name, Kaggle access: the bundle dataset downloaded instead and verified',
      r['verified'] and not r['error'] and r['manifest'] == WANT[:16] and r['downloads'] == 1 and r['names_older'], r)
r = run('3-older-zip-offline', upload=A.stale, kaggle_ok=False)
check('3 the older zip, no Kaggle access: STOP before anything else, no verified bundle', r['error'].startswith('STOP') and not r['verified'] and r['downloads'] == 0, r)
r = run('4-older-dataset', dataset=A.stale)
check('4 no zip, the dataset holds an older bundle: STOP, no verified bundle', r['error'].startswith('STOP') and not r['verified'] and r['downloads'] == 1, r)
r = run('5-older-folder', upload=GOOD, left=A.stale)
check("5 ROOT/bundle of an older release: moved to bundle.old, the release's zip used", r['verified'] and r['moved'] and r['manifest'] == WANT[:16] and r['downloads'] == 0, r)
print(f'{sum(RESULTS)}/{len(RESULTS)} passed; release {A.release} (MANIFEST {WANT[:16]}), older zip {A.stale} (MANIFEST {STALE_SHA[:16]}); work dir {W}')
sys.exit(0 if all(RESULTS) else 1)
