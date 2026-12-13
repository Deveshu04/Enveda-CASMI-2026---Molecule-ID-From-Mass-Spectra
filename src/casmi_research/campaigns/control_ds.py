"""Provenance: original.

The remote queue of a slot: private dataset your-username/casmi26-a100-control-<a|b> holding control.json
({"cancel": [names], "note": "..."}, optional "end_now": true) and queue/<job>/, ship/<name>/ folders (CONTRACT.md).
The controller downloads its latest version every POLL_MIN minutes; a job name it already knows is never run again.

    python src/casmi_research/campaigns/control_ds.py <a|b|owner/slug> show
    python src/casmi_research/campaigns/control_ds.py <a|b|owner/slug> init [--note "slot A initial"]
    python src/casmi_research/campaigns/control_ds.py <a|b|owner/slug> add [--job <job_dir> ...] [--ship <ship_dir> ...]
                                                                [--cancel <name> ...] [--note "..."]

init replaces everything with control.json {"cancel": [], "note": ...} and queue/README.md (creates the dataset if missing).
add downloads the latest version, adds the job and ship folders (job.json checked as the controller checks it, name = folder),
appends cancellations, sets the note, uploads a new version (--dir-mode zip, so folders stay folders) and checks the listing.
A --job folder holding a copy of an src/casmi_research/rejudge/ module that differs from its source is refused before anything is
downloaded (module_copies.py, as build_jobtest.py and build_release.py).
"""
import argparse, glob, json, os, shutil, subprocess, sys, tarfile, time, types, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import controller, module_copies

README = '''Remote queue of one A100 slot (docs/08-compute-campaigns.md). Put job folders (job.json + code) here as queue/<name>/
and ship folders as ship/<name>/ in a new version of this dataset; keep control.json. Use src/casmi_research/campaigns/control_ds.py.
'''


def kg(*a, cwd=None):
    r = subprocess.run(['py', '-3.14', '-m', 'kaggle', *a], cwd=cwd, env=dict(os.environ, PYTHONUTF8='1'), capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def listing(slug):
    names, token = set(), None
    for _ in range(10):
        rc, out = kg('datasets', 'files', slug, '--page-size', '200', *(['--page-token', token] if token else []))
        if rc:
            return None
        token = next((l.split('=', 1)[1].strip() for l in out.splitlines() if l.startswith('Next Page Token = ')), None)
        names |= {l.split()[0] for l in out.splitlines() if l.strip() and not l.startswith(('name ', '---', 'Next Page'))}
        if not token:
            return names


def download(slug, dest):
    rc, out = kg('datasets', 'download', slug, '-p', dest, '--unzip')
    if rc:
        sys.exit(f'download of {slug} failed: {out[-300:]}')
    for z in glob.glob(os.path.join(dest, '*.zip')) + glob.glob(os.path.join(dest, '*.tar')):
        d = z[:-4]
        if not os.path.isdir(d):
            (zipfile.ZipFile(z).extractall(d) if z.endswith('.zip') else tarfile.open(z).extractall(d))
        os.remove(z)


def upload(slug, stage, note):
    json.dump(dict(title='CASMI26 A100 control ' + slug.rsplit('-', 1)[-1].upper(), id=slug, licenses=[dict(name='other')]),
              open(os.path.join(stage, 'dataset-metadata.json'), 'w'))
    cwd, base = os.path.split(os.path.abspath(stage))
    rc, out = kg('datasets', 'version', '-p', base, '-m', note[:200], '--dir-mode', 'zip', cwd=cwd)
    if rc and kg('datasets', 'status', slug)[0]:
        rc, out = kg('datasets', 'create', '-p', base, '--dir-mode', 'zip', cwd=cwd)
    os.remove(os.path.join(stage, 'dataset-metadata.json'))
    if rc:
        sys.exit(f'upload to {slug} failed: {out[-400:]}')
    for _ in range(60):
        time.sleep(10)
        if 'ready' in kg('datasets', 'status', slug)[1]:
            break
    want = {os.path.relpath(os.path.join(r, f), stage).replace(os.sep, '/') for r, _, fs in os.walk(stage) for f in fs}
    for _ in range(12):
        names = listing(slug) or set()
        if want <= names:
            break
        time.sleep(10)
    missing = sorted(want - names)
    print(slug, 'ready;', len(names), 'files listed;', 'all present' if not missing else f'MISSING {missing}')
    return not missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('slot'); ap.add_argument('action', choices=['show', 'init', 'add'])
    ap.add_argument('--job', action='append', default=[]); ap.add_argument('--ship', action='append', default=[])
    ap.add_argument('--cancel', action='append', default=[]); ap.add_argument('--note')
    a = ap.parse_args()
    stale = module_copies.refusal(a.job)
    if stale:
        sys.exit(stale)
    slug = a.slot if '/' in a.slot else f'your-username/casmi26-a100-control-{a.slot.lower()}'
    stage = os.path.join('runs', 'control-ds', f'{slug.split("/")[1]}-{time.strftime("%m%d-%H%M%S")}')
    os.makedirs(stage)
    if a.action == 'init':
        os.makedirs(os.path.join(stage, 'queue'))
        open(os.path.join(stage, 'queue', 'README.md'), 'w', newline='\n').write(README)
        note = a.note or f'slot {slug.rsplit("-", 1)[-1].upper()} initial'
        json.dump(dict(cancel=[], note=note), open(os.path.join(stage, 'control.json'), 'w', newline='\n'))
        sys.exit(0 if upload(slug, stage, f'init: {note}') else 1)
    download(slug, stage)
    ctl = json.load(open(os.path.join(stage, 'control.json')))
    if a.action == 'show':
        print(json.dumps(ctl))
        for r, _, fs in sorted(os.walk(stage)):
            for f in sorted(fs):
                print(' ', os.path.relpath(os.path.join(r, f), stage).replace(os.sep, '/'))
        return
    for d in a.job:
        spec = json.load(open(os.path.join(d, 'job.json')))
        controller.Controller.validate(types.SimpleNamespace(cores_total=120, gpu_total=19.5), spec, d)
        name = os.path.basename(os.path.normpath(d))
        assert spec['name'] == name, f'{d}: job.json name {spec["name"]!r} is not the folder name'
        dst = os.path.join(stage, 'queue', name)
        assert not os.path.exists(dst), f'queue/{name} is already in {slug}: a job name runs once; use a new name'
        shutil.copytree(d, dst, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for d in a.ship:
        name = os.path.basename(os.path.normpath(d))
        spec = json.load(open(os.path.join(d, 'ship.json')))
        assert isinstance(spec.get('needs'), str) and os.path.exists(os.path.join(d, 'kernel-metadata.json')), d
        shutil.copytree(d, os.path.join(stage, 'ship', name), dirs_exist_ok=True)
    ctl['cancel'] = sorted(set(ctl.get('cancel') or []) | set(a.cancel))
    if a.note is not None:
        ctl['note'] = a.note
    json.dump(ctl, open(os.path.join(stage, 'control.json'), 'w', newline='\n'))
    what = ', '.join([f'job {os.path.basename(os.path.normpath(d))}' for d in a.job] + [f'ship {os.path.basename(os.path.normpath(d))}' for d in a.ship]
                     + [f'cancel {c}' for c in a.cancel]) or 'note'
    sys.exit(0 if upload(slug, stage, f'add {what}') else 1)


if __name__ == '__main__':
    main()
