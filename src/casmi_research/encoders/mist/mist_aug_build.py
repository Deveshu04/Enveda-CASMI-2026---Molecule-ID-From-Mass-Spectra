"""Provenance: original.

Builds the files of dataset your-username/casmi26-mist-aug (Kaggle kernel with internet, CPU).

Downloads five files of Zenodo record 23303289 (MIT) and coleygroup/MIST at a pinned commit (MIT), checks every file
against the Zenodo md5 and the sha256 of the repository's `src/mist/artifacts.json`, unpacks the two compact feature
archives (Kaggle would unpack them anyway), adds RDKit wheels for Python 3.11 and 3.12, and writes MANIFEST.json with
the size and sha256 of every output file. Then a CPU smoke check with the vendored code: strict load of both
encoders, fingerprint Tanimoto on test rows with a threshold calibrated on validation rows, and a comparison of every
tensor of FRIGID's `mist_msg.pt` / `mist_canopus.pt` (kvswim/frigidckpts-casmi26) with the aug encoders.
"""
import glob, hashlib, json, os, shutil, subprocess, sys, tarfile, time, urllib.request
import numpy as np

T0 = time.time()
OUT = '/kaggle/working/mist_aug'
COMMIT = '48e339be6535546c87ba4f6b81a0f787c2e4ac40'
RECORD = 'https://zenodo.org/api/records/23303289'
FILES = {
    'mist_msg_aug.ckpt': (289222437, '3e92179240e3043733627d720f4b7b86', '9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177'),
    'mist_canopus_aug.ckpt': (289222801, '7ae9eebf590c52dbee7df4c7f151c470', '9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195'),
    'msg_compact.tar.gz': (15682874, '13e86837ee49ea81e15f3d096cc636ec', 'a19e657a802cf5869d97b3486c7ce41021cba9c9a6279818e5d186307e3e7a35'),
    'canopus_compact.tar.gz': (976436, '387b72b057544914208c2e4385877be6', 'a0f37bf096dccff22c706532c5ddbf841145f28a98173414fbf9f76b5d34dcb8'),
    'glacier_msg.ckpt': (54264785, '66bb00aaa652a21cca94e254b38554e5', 'f43322c71802eafd1fe35886598df9b95649c9074a24d5fb5b84733159ea8fdb'),
}
WHEELS = (('3.11', 'cp311'), ('3.12', 'cp312'))
RDKIT = 'rdkit==2025.3.6'
say = lambda *a: print(f'[{time.time() - T0:.0f}s]', *a, flush=True)


def digests(path):
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            md5.update(b); sha.update(b)
    return md5.hexdigest(), sha.hexdigest()


def fetch(url, path, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'generic-client'})
            with urllib.request.urlopen(req, timeout=120) as r, open(path + '.part', 'wb') as f:
                shutil.copyfileobj(r, f, 1 << 22)
            os.replace(path + '.part', path)
            return
        except Exception as e:
            say('retry', url, repr(e)[:200])
            time.sleep(20 * (k + 1))
    raise RuntimeError('download failed: ' + url)


def safe_extract(archive, dest, strip=0):
    with tarfile.open(archive) as t:
        for m in t.getmembers():
            parts = m.name.split('/')[strip:]
            if not parts or m.issym() or m.islnk() or any(p in ('', '..') for p in parts) or m.name.startswith('/'):
                continue
            m.name = '/'.join(parts)
            t.extract(m, dest, **({'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}))


os.makedirs(OUT, exist_ok=True)
DL = '/kaggle/tmp_dl'
os.makedirs(DL, exist_ok=True)
record = json.load(urllib.request.urlopen(urllib.request.Request(RECORD, headers={'User-Agent': 'generic-client'}), timeout=60))
zen = {f['key']: (f['size'], f['checksum'].split(':')[1], f['links']['self']) for f in record['files']}
say('zenodo record', record['id'], record['metadata'].get('publication_date'), record['metadata'].get('license'), 'revision', record.get('revision'))
checks = {}
for name, (size, md5, sha) in FILES.items():
    assert zen[name][:2] == (size, md5), (name, zen[name][:2], size, md5)
    path = f'{DL}/{name}'
    fetch(zen[name][2], path)
    got = (os.path.getsize(path),) + digests(path)
    checks[name] = dict(url=zen[name][2], bytes=got[0], md5=got[1], sha256=got[2], md5_ok=got[1] == md5, sha256_catalog_ok=got[2] == sha)
    assert got == (size, md5, sha), (name, got)
    say(name, 'ok', got)
for name in ('mist_msg_aug.ckpt', 'mist_canopus_aug.ckpt', 'glacier_msg.ckpt'):
    os.makedirs(f'{OUT}/checkpoints', exist_ok=True)
    shutil.move(f'{DL}/{name}', f'{OUT}/checkpoints/{name}')
for name in ('msg_compact.tar.gz', 'canopus_compact.tar.gz'):
    safe_extract(f'{DL}/{name}', OUT)
    os.remove(f'{DL}/{name}')
src_tar = f'{DL}/mist-{COMMIT[:7]}.tar.gz'
fetch(f'https://codeload.github.com/coleygroup/MIST/tar.gz/{COMMIT}', src_tar)
checks['coleygroup-MIST.tar.gz'] = dict(url=f'https://github.com/coleygroup/MIST/tree/{COMMIT}', commit=COMMIT, bytes=os.path.getsize(src_tar), sha256=digests(src_tar)[1])
safe_extract(src_tar, f'{OUT}/mist_src', strip=1)
catalog = json.load(open(f'{OUT}/mist_src/src/mist/artifacts.json'))['artifacts']
for name, (size, md5, sha) in FILES.items():
    assert any(a['filename'] == name and a['sha256'] == sha for a in catalog.values()), name
os.makedirs(f'{OUT}/wheels', exist_ok=True)
for py, tag in WHEELS:
    subprocess.run([sys.executable, '-m', 'pip', 'download', '-q', '--no-deps', '--only-binary=:all:', '--python-version', py,
                    '--implementation', 'cp', '--abi', tag, '--platform', 'manylinux_2_28_x86_64', '--platform', 'manylinux2014_x86_64',
                    '-d', f'{OUT}/wheels', RDKIT], check=False)
say('wheels', sorted(os.listdir(f'{OUT}/wheels')))
try:
    import rdkit  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps'] + glob.glob(f'{OUT}/wheels/*cp%d%d*.whl' % sys.version_info[:2]), check=True)

sys.path.insert(0, f'{OUT}/mist_src/src')
import torch
from mist.models import ScaledMIST, count_parameters
from mist.data.compact import CompactFeatureDataset, collate_compact
from mist.metrics import calibrate_threshold, tanimoto_scores
torch.set_num_threads(os.cpu_count())
smoke, enc_sd = {}, {}
for ds, ck in (('msg', 'mist_msg_aug.ckpt'), ('canopus', 'mist_canopus_aug.ckpt')):
    c = torch.load(f'{OUT}/checkpoints/{ck}', map_location='cpu', weights_only=True)
    model = ScaledMIST(**c['config']['model'])
    model.load_state_dict(c['ema_model'], strict=True)
    model.eval()
    enc_sd[ds] = c['ema_model']
    res = dict(kind=c.get('checkpoint_kind'), step=c.get('step'), config=c['config'], params=count_parameters(model),
               source_checkpoint_sha256=c.get('source_checkpoint_sha256'))
    for split, n in (('val', 2048), ('test', 2048)):
        d = CompactFeatureDataset(f'{OUT}/data/compact/{ds}/{split}')
        rows = np.random.default_rng(0).choice(len(d), min(n, len(d)), replace=False)
        P, Y = [], []
        with torch.inference_mode():
            for i in range(0, len(rows), 128):
                b = collate_compact([d[int(j)] for j in rows[i:i + 128]])
                Y.append(b.pop('targets').numpy()); b.pop('row_indices')
                P.append(model(b)[0].float().numpy())
        P, Y = np.concatenate(P), np.concatenate(Y)
        if split == 'val':
            thr = calibrate_threshold(P, Y)[0]
        res[split] = dict(rows=len(d), sampled=len(rows), threshold=float(thr), mean_tanimoto=float(tanimoto_scores(P, Y, thr).mean()),
                          mean_cosine=float(((P / np.linalg.norm(P, axis=1, keepdims=True)) * (Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-9))).sum(1).mean()))
    smoke[ds] = res
    say(ds, json.dumps({k: v for k, v in res.items() if k != 'config'}))


def tensor_keys(sd):
    return {hashlib.sha256(v.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest(): k for k, v in sd.items() if hasattr(v, 'shape')}


same = {}
for name in ('mist_msg.pt', 'mist_canopus.pt'):
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True)
    if not hits:
        same[name] = 'not attached'
        continue
    try:
        c = torch.load(hits[0], map_location='cpu', weights_only=True)
    except Exception as e:
        say(name, 'needs a full unpickle', repr(e)[:160])
        c = torch.load(hits[0], map_location='cpu', weights_only=False)
    sd = c.get('state_dict', c)
    sd = {k: v for k, v in sd.items() if hasattr(v, 'shape')}
    ours = tensor_keys(sd)
    same[name] = dict(tensors=len(ours), params=int(sum(v.numel() for v in sd.values())),
                      shapes_sample={k: list(v.shape) for k, v in list(sd.items())[:6]},
                      **{f'identical_tensors_in_{ds}_aug': len(set(ours) & set(tensor_keys(enc_sd[ds]))) for ds in enc_sd},
                      **{f'{ds}_aug_params': int(sum(v.numel() for v in enc_sd[ds].values())) for ds in enc_sd})
    say(name, json.dumps(same[name]))

for f in ('LICENSE.md', 'NOTICE.md'):
    assert os.path.isfile(f'{OUT}/mist_src/{f}')
files = {}
for root, _, names in os.walk(OUT):
    for n in sorted(names):
        p = os.path.join(root, n)
        files[os.path.relpath(p, OUT)] = dict(bytes=os.path.getsize(p), sha256=digests(p)[1])
manifest = dict(
    dataset='your-username/casmi26-mist-aug', built_unix=time.time(),
    sources=dict(zenodo=dict(record='https://zenodo.org/records/23303289', doi='10.5281/zenodo.23303289', license='MIT',
                             revision=record.get('revision'), publication_date=record['metadata'].get('publication_date')),
                 github=dict(repo='https://github.com/coleygroup/MIST', commit=COMMIT, license='MIT (LICENSE.md; GLACIER code: LICENSES/ms-pred.txt)'),
                 wheels=dict(spec=RDKIT, index='https://pypi.org', license='BSD-3-Clause')),
    downloads=checks, smoke=smoke, frigid_vs_aug=same, files=files)
json.dump(manifest, open(f'{OUT}/MANIFEST.json', 'w'), indent=1, default=str)
shutil.rmtree(DL, ignore_errors=True)
say('done', len(files), 'files', sum(v['bytes'] for v in files.values()), 'bytes')
