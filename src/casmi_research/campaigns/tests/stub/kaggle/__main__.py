"""Provenance: original.

Stand-in for the Kaggle CLI in the controller tests: datasets live under $KSTUB/<owner>/<slug>/, pushes are logged to
$KSTUB/pushed.jsonl, calls to $KSTUB/calls.jsonl. $KSTUB/fail.json {"<verb>": n} makes the next n calls of that verb fail."""
import json, os, shutil, sys, tarfile, time

S = os.environ['KSTUB']
a = sys.argv[1:]
open(os.path.join(S, 'calls.jsonl'), 'a').write(json.dumps(dict(t=time.time(), argv=a, home=os.environ.get('HOME'))) + '\n')


def opt(flag, default=None):
    return a[a.index(flag) + 1] if flag in a else default


def fail(verb):
    p = os.path.join(S, 'fail.json')
    f = json.load(open(p)) if os.path.exists(p) else {}
    if f.get(verb, 0) > 0:
        f[verb] -= 1
        json.dump(f, open(p + f'.{os.getpid()}', 'w'))
        os.replace(p + f'.{os.getpid()}', p)
        msg = f.get(verb + '_msg', '500 Internal Server Error (stub)')
        print(msg)
        sys.exit(1)


def ds(slug):
    return os.path.join(S, *slug.split('/'))


if a[:1] == ['--version']:
    print('Kaggle CLI stub'); sys.exit(0)
verb = ' '.join(a[:2])
fail(verb)
if '-p' in a and os.path.exists(os.path.join(opt('-p'), 'dataset-metadata.json')) and verb != 'datasets download':
    fail(verb + ' ' + json.load(open(os.path.join(opt('-p'), 'dataset-metadata.json')))['id'])
if verb == 'kernels push':
    fail(verb + ' ' + json.load(open(os.path.join(opt('-p'), 'kernel-metadata.json')))['id'])
if verb == 'datasets status':
    if not os.path.isdir(ds(a[2])):
        print('403 Client Error: Forbidden'); sys.exit(1)
    print('ready'); sys.exit(0)
if verb == 'datasets files':
    if not os.path.isdir(ds(a[2])):
        print('403 Client Error: Forbidden'); sys.exit(1)
    for r, _, fs in os.walk(ds(a[2])):
        for f in fs:
            print(os.path.relpath(os.path.join(r, f), ds(a[2])).replace(os.sep, '/'))
    sys.exit(0)
if verb == 'datasets download':
    src, dest = ds(a[2]), opt('-p', '.')
    if not os.path.isdir(src):
        print('403 Client Error: Forbidden'); sys.exit(1)
    os.makedirs(dest, exist_ok=True)
    if '-f' in a:
        shutil.copy(os.path.join(src, opt('-f')), dest)
    else:
        shutil.copytree(src, dest, dirs_exist_ok=True)
    print('downloaded'); sys.exit(0)
if verb in ('datasets version', 'datasets create'):
    folder = opt('-p')
    meta = json.load(open(os.path.join(folder, 'dataset-metadata.json')))
    dst = ds(meta['id'])
    if verb == 'datasets version' and not os.path.isdir(dst):
        print('403 Client Error: Forbidden for url'); sys.exit(1)
    if verb == 'datasets create' and os.path.isdir(dst):
        print('dataset already exists'); sys.exit(1)
    shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst)
    for f in os.listdir(folder):
        if f == 'dataset-metadata.json':
            continue
        if f.endswith('.tar'):
            with tarfile.open(os.path.join(folder, f)) as t:
                t.extractall(os.path.join(dst, f[:-4]))
        elif os.path.isfile(os.path.join(folder, f)):
            shutil.copy(os.path.join(folder, f), dst)
        elif os.path.isdir(os.path.join(folder, f)) and opt('--dir-mode') == 'zip':
            shutil.copytree(os.path.join(folder, f), os.path.join(dst, f))
    open(os.path.join(S, 'versions.jsonl'), 'a').write(json.dumps(dict(t=time.time(), slug=meta['id'], verb=verb, note=opt('-m'), files=sorted(os.listdir(dst)))) + '\n')
    print('Dataset version is being created.' if verb == 'datasets version' else 'Your private Dataset is being created.'); sys.exit(0)
if verb == 'kernels push':
    meta = json.load(open(os.path.join(opt('-p'), 'kernel-metadata.json')))
    open(os.path.join(S, 'pushed.jsonl'), 'a').write(json.dumps(dict(t=time.time(), id=meta['id'])) + '\n')
    print(f"Kernel version 1 successfully pushed.  Please check progress at https://www.kaggle.com/code/{meta['id']}"); sys.exit(0)
print('stub: unknown command', a); sys.exit(2)
