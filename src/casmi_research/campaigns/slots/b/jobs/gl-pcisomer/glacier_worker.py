#!/usr/bin/env python
# Provenance: original.
"""Stock GLACIER spectra for candidate structures, in resumable shards: the pipeline's own model, settings and post-processing.

    python glacier_worker.py --glpkg <casmi26-glacier dir> --site <simulator site> --structures <parquet|csv> --out <dir>
        [--device cuda:0] [--worker K --workers N | --claim] [--loaders L] [--bs 32] [--shard-size 2000] [--formulas]
        [--stop-at <unix time>] [--stop-file <path>] [--max-shards M] [--limit N] [--skip-dir <dir> ...] [--skip-list <json>] [--threads T]
        [--install-site --wheels <dir>]

Every structure is predicted as [M+H]+ with instrument token 'QTOF' (the token gl_runner gives the competition's timsTOF
spectra) at 20, 40 and 60 eV, as gl_runner.Predictor does in the notebook: gl_runner.canon canonicalisation (structures it
rejects get no spectrum), TreeProcessor.featurize_tree, IntenDataset.collate_fn, JointModel.predict_inten_frag_batch with
deterministic algorithms, gl_runner.post (drop <= 0, merge m/z rounded to 4 decimals by MAX, 100 strongest, max 1).
Batches follow gl_runner's rule: structures sorted by (heavy atoms, canonical SMILES), at most --bs predictions and
predictions * N_max^2 <= bs * 1600. Two differences, neither of which changes a value: featurisation runs in --loaders CPU
processes (batches reach this process pickled through pipes, never through /dev/shm), and each structure is featurised and
sent once and repeated for its three energies on the GPU.

--formulas: each peak also gets the formula of its fragment, from the output row that gave the peak its (maximum)
intensity: neutral formula = that fragment's heavy atoms with their hydrogens plus the row's hydrogen shift (-6..+6), in Hill
order (C, H, then alphabetical); ion = 0 for the rows GLACIER shifts by the adduct (peak = [M+H]+ of the neutral formula),
1 for its radical-cation rows (peak = [M]+, the neutral formula minus one electron). Checked against the m/z: a peak whose
|formula mass - m/z| > 0.01 is counted as formula_mismatch.

Shard s = structures s*size .. (s+1)*size-1 in file order -> <out>/shards/sNNNNN.npz, written once, atomically; a shard
present in <out>/shards or in a --skip-dir, or listed in the --skip-list file (json list of shard numbers), is skipped, so
a later run continues where an earlier one stopped. Shards go to workers by s % workers == worker, or with --claim to whichever worker creates <out>/shards/sNNNNN.claim first (a claim of a
dead process is taken over). SIGTERM, --stop-at, --stop-file or <out>/STOP end the worker; an unfinished shard is dropped.

npz: pid int64[n]; ok bool[n] (False: rejected by canonicalisation or featurisation; reason in why str[n]);
     cnt uint16[n, 3] peaks per structure and energy (0 = no prediction); ces float32[3]; mz float32[P] and it float32[P]
     concatenated in (structure, energy) order with m/z ascending; with --formulas fid int32[P] indexing forms str[F]
     (neutral formulas) and ion int8[P].
progress_w<K>.jsonl: per shard seconds, predictions, predictions/s, GPU seconds, loader wait, peak GPU memory, failures.
"""
import os, sys

if '--threads' in sys.argv and int(sys.argv[sys.argv.index('--threads') + 1]) > 0:
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[v] = sys.argv[sys.argv.index('--threads') + 1]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse, hashlib, json, signal, time, types
import numpy as np

CES, ADDUCT, INSTR = (20.0, 40.0, 60.0), '[M+H]+', 'QTOF'
ATOM_BUDGET_PER_BS = 40 * 40
STOCK = {'gl_runner.py': '5c4f74313ac54263d05d987c39d012d81ec57c5f35e1095ecd49a5bcb6440fca',
         'ckpt/glacier.pt': '9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12'}
SIG = dict(pending=False)


def on_term(*_):
    SIG['pending'] = True


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def runner(glpkg, site, install=False, wheels=None, any_rdkit=False):
    """gl_runner of the stock package (hashes checked) with its environment on the simulator site; installs the site only
    with install=True, otherwise the site must be ready (marker .ice_site_ok), as the campaign's SITE is."""
    glpkg = os.path.abspath(glpkg)
    if SIG.get('runner'):
        return SIG['runner']
    bad = {f: sha256(os.path.join(glpkg, f)) for f in STOCK if sha256(os.path.join(glpkg, f)) != STOCK[f]}
    if bad:
        raise SystemExit(f'{glpkg} is not the stock GLACIER package: {bad}')
    sys.path.insert(0, glpkg)
    import gl_runner as G
    log = G.Log()
    if not install and site.lower() != 'none':
        def ready(wdir, s, log):
            if not os.path.exists(os.path.join(s, '.ice_site_ok')):
                raise RuntimeError(f'no ready simulator site at {s}')
        G.install_site = ready
    rdkit_version = G.setup_env(types.SimpleNamespace(pkg=glpkg, site=site, wheels=wheels, any_rdkit=any_rdkit), log)
    SIG['runner'] = (G, log, rdkit_version)
    return SIG['runner']


def no_shm(_):
    """DataLoader worker_init_fn: batches go back pickled by value through the worker's pipe, never as /dev/shm tensors."""
    import torch
    from multiprocessing.reduction import ForkingPickler as P
    lib = lambda x: getattr(x, '__module__', '').split('.')[0] in ('torch', 'dgl')
    for k in [k for k, v in P._extra_reducers.items() if lib(k) or lib(v)]:
        del P._extra_reducers[k]
    if b'multiprocessing.reductions' in bytes(P.dumps(torch.zeros(1))):
        raise RuntimeError('loader worker would still share tensors through /dev/shm')


def plan_batches(order, heavy, bs, n_ce=len(CES)):
    """gl_runner's rule on structures (n_ce predictions each): <= bs predictions and predictions * N_max^2 <= bs * 1600."""
    out, cur, mx = [], [], 0
    for i in order:
        n = max(mx, int(heavy[i]))
        k = n_ce * (len(cur) + 1)
        if cur and (k > bs or k * n * n > bs * ATOM_BUDGET_PER_BS):
            out.append(cur)
            cur, n = [], int(heavy[i])
        cur.append(i)
        mx = n
    if cur:
        out.append(cur)
    return out


class Batches:
    """Dataset of planned batches: featurises the structures of one batch and collates them (once per structure)."""

    def __init__(self, batches, canon, fcfg, elements):
        self.batches, self.canon, self.fcfg, self.el = batches, canon, fcfg, {e: i for i, e in enumerate(elements)}
        self.tp = None

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, i):
        import ms_pred.common as common
        from ms_pred.glacier import dataset as gl_ds
        if self.tp is None:
            self.tp = gl_ds.TreeProcessor(pe_embed_k=self.fcfg.pe_embed_k, root_encode='graphormer', embed_elem_group=self.fcfg.embed_elem_group,
                                          multi_hop_max_dist=self.fcfg.multi_hop_max_dist)
        items, idx, fail, sym, hs = [], [], [], [], []
        for j in self.batches[i]:
            try:
                feat = dict(self.tp.featurize_tree({'root_canonical_smiles': self.canon[j], 'adduct': ADDUCT, 'collision_energy': 0.0},
                                                   include_inten_targs=False, include_frag_targs=False))
                feat['collision_energy'] = 0.0
                it = {'name': '', 'adduct': common.ion2onehot_pos[ADDUCT], 'precursor': 0.0,
                      'instrument': common.instrument2onehot_pos.get(INSTR, common.instrument2onehot_pos.get('Orbitrap', 0))}
                it.update(feat)
                s = np.array([self.el[x] for x in feat['atom_symbols']], np.int64)
                items.append(it); idx.append(j); sym.append(s); hs.append(feat['atom_hs'].numpy().astype(np.int64))
            except Exception as e:
                fail.append((j, f'featurise {e!r}'[:200]))
        return dict(batch=gl_ds.IntenDataset.collate_fn(items) if items else None, idx=idx, fail=fail, sym=sym, hs=hs)


class _Single:
    """Featurises one structure in this process (the fallback when a batch fails, as gl_runner splits failing batches)."""

    def __init__(self, canon, fcfg, elements):
        self.b = Batches([], canon, fcfg, elements)

    def __getitem__(self, j):
        self.b.batches = [[j]]
        return self.b[0]


def expand(b, dev, ces=CES):
    """Collated batch of B structures (on dev) -> the batch of B * len(ces) predictions gl_runner would collate: every tensor
    row repeated per energy (atom_form_vecs, packed, segment by segment), collision_engs = the energies."""
    import torch
    n = len(ces)
    B = int(b['num_atoms'].shape[0])
    rep = torch.arange(B, device=dev).repeat_interleave(n)
    o = dict(b)
    for k in ('adducts', 'masses', 'adduct_mass_shifts', 'precursor_mzs', 'root_form_vecs', 'adj_matrices', 'atom_hs', 'total_hs', 'num_atoms',
              'instruments'):
        if isinstance(o.get(k), torch.Tensor):
            o[k] = o[k][rep]
    o['graphormer_input'] = {k: v[rep] for k, v in b['graphormer_input'].items()}
    na = b['num_atoms'].tolist()
    off = np.concatenate([[0], np.cumsum(na)[:-1]]).astype(np.int64)
    seg = np.concatenate([np.arange(s, s + m) for s, m in zip(off, na) for _ in range(n)])
    o['atom_form_vecs'] = b['atom_form_vecs'][torch.from_numpy(seg).to(dev)]
    o['collision_engs'] = torch.tensor(ces, dtype=torch.float32, device=dev).repeat(B)
    o['smis'] = [s for s in b['smis'] for _ in range(n)]
    o['names'] = [s for s in b['names'] for _ in range(n)]
    return o


def post_src(sp, k=100):
    """= gl_runner.post (identical m/z and intensities) plus, per kept peak, the row of sp that gave its maximum."""
    rows = np.nonzero((sp[:, 1] > 0) & (sp[:, 0] > 0))[0]
    if len(rows) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
    s = sp[rows]
    key = np.round(s[:, 0].astype(np.float64), 4)
    u, inv = np.unique(key, return_inverse=True)
    it = np.zeros(len(u), np.float64)
    np.maximum.at(it, inv, s[:, 1].astype(np.float64))
    o = np.lexsort((-s[:, 1].astype(np.float64), inv))
    src = rows[o[np.r_[0, np.nonzero(np.diff(inv[o]))[0] + 1]]]
    if len(u) > k:
        o = np.argsort(-it, kind='stable')[:k]
        u, it, src = u[o], it[o], src[o]
    o = np.argsort(u)
    u, it, src = u[o], it[o], src[o]
    return u.astype(np.float32), (it / it.max()).astype(np.float32), src


class Formulas:
    """Fragment-ion formulas of output rows (see the module docstring)."""

    def __init__(self, common, max_broken_bonds, adduct=ADDUCT):
        self.el = list(common.VALID_ELEMENTS)
        self.h = self.el.index('H')
        self.mass = np.array([common.ELEMENT_TO_MASS[e] for e in self.el], np.float64)
        self.e_mass = common.ELECTRON_MASS
        self.nh = 2 * max_broken_bonds + 1
        self.mbb = max_broken_bonds
        self.add_h = {'[M+H]+': 1}[adduct]
        rest = sorted(e for e in self.el if e not in ('C', 'H'))
        self.hill_c = [self.el.index(e) for e in ['C', 'H'] + rest]
        self.hill_nc = [self.el.index(e) for e in sorted(self.el)]
        self.cache = {}

    def counts(self, masks, src, sym, hs):
        """masks bool[k, N_pad] (fragment of each kept row), src rows -> neutral counts int[k, len(elements)] (fragment atoms,
        their hydrogens, the row's hydrogen shift) and ion int8[k] (0: protonated, [M+H]+ of that formula; 1: radical, [M]+)."""
        m = masks[:, :len(sym)].astype(np.int64)
        onehot = np.zeros((len(sym), len(self.el)), np.int64)
        onehot[np.arange(len(sym)), sym] = 1
        c = m @ onehot
        p = src % (2 * self.nh)
        c[:, self.h] += m @ hs + (p % self.nh - self.mbb)
        return c, (p // self.nh).astype(np.int8)

    def text(self, row):
        t = tuple(row)
        s = self.cache.get(t)
        if s is None:
            order = self.hill_c if row[self.el.index('C')] > 0 else self.hill_nc
            s = ''.join(self.el[i] + (str(row[i]) if row[i] > 1 else '') for i in order if row[i] > 0)
            self.cache[t] = s
        return s

    def mz(self, c, ion):
        return c @ self.mass + np.where(ion == 0, self.add_h * self.mass[self.h], 0.0) - self.e_mass


def start_time(pid):
    try:
        with open(f'/proc/{pid}/stat') as f:
            s = f.read().rsplit(')', 1)[1].split()
        return '' if s[0] == 'Z' else s[19]
    except (OSError, IndexError):
        return ''


def claim(shards, s):
    path = os.path.join(shards, f's{s:05d}.claim')
    me = f'{os.getpid()}:{start_time(os.getpid())}'
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, me.encode()); os.close(fd)
            return path
        except FileExistsError:
            try:
                pid, st = open(path).read().split(':')
            except (OSError, ValueError):
                return None
            if pid.isdigit() and st and start_time(int(pid)) == st:
                return None
            try:
                os.rename(path, f'{path}.stale{os.getpid()}')
                os.remove(f'{path}.stale{os.getpid()}')
            except OSError:
                return None
    return None


def read_structures(path):
    import pandas as pd
    st = pd.read_parquet(path) if path.endswith('.parquet') else pd.read_csv(path)
    if 'pid' not in st.columns:
        st['pid'] = np.arange(len(st))
    return st


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--glpkg', required=True); ap.add_argument('--site', required=True)
    ap.add_argument('--structures', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda'); ap.add_argument('--worker', type=int, default=0); ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--claim', action='store_true'); ap.add_argument('--loaders', type=int, default=2)
    ap.add_argument('--bs', type=int, default=32); ap.add_argument('--shard-size', type=int, default=2000)
    ap.add_argument('--formulas', action='store_true'); ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--stop-at', type=float, default=0.0); ap.add_argument('--stop-file', default='')
    ap.add_argument('--max-shards', type=int, default=0); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--skip-dir', action='append', default=[]); ap.add_argument('--skip-list', default='')
    ap.add_argument('--prefetch', type=int, default=4)
    ap.add_argument('--install-site', action='store_true'); ap.add_argument('--wheels', default=None)
    ap.add_argument('--any-rdkit', action='store_true', help='plumbing tests only: predictions are not the pipeline\'s')
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    G, log, rdkit_version = runner(a.glpkg, a.site, a.install_site, a.wheels, a.any_rdkit)
    import torch
    import ms_pred.common as common
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit('cuda requested but torch.cuda.is_available() is False')
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    dev = a.device
    model = G.load_model(os.path.abspath(a.glpkg), dev, log)
    fcfg = types.SimpleNamespace(pe_embed_k=model.pe_embed_k, embed_elem_group=model.embed_elem_group, multi_hop_max_dist=model.multi_hop_max_dist)
    F = Formulas(common, model.max_broken_bonds)
    shards = os.path.join(a.out, 'shards')
    os.makedirs(shards, exist_ok=True)
    st = read_structures(a.structures)
    if a.limit:
        st = st.iloc[:a.limit]
    n_shards = -(-len(st) // a.shard_size)
    todo = list(range(n_shards)) if a.claim else [s for s in range(n_shards) if s % a.workers == a.worker]
    on_gpu = dev.startswith('cuda')
    gpu = torch.cuda.get_device_name(torch.device(dev)) if on_gpu else 'cpu'
    log(f'glacier worker {a.worker}/{a.workers} on {dev} ({gpu}); torch {torch.__version__}, rdkit {rdkit_version}, numba {G.HAVE_NUMBA}; '
        f'{len(st)} structures, {len(todo)} of {n_shards} shards ' + ('open to claim' if a.claim else 'assigned') +
        f'; bs {a.bs}, loaders {a.loaders}, formulas {a.formulas}')
    deadline = a.stop_at if a.stop_at > 0 else float('inf')
    progress = open(os.path.join(a.out, f'progress_w{a.worker}.jsonl'), 'a')
    done, held = 0, None
    skip = set(json.load(open(a.skip_list))) if a.skip_list else set()

    def run(batch):
        out = model.predict_inten_frag_batch(expand(G._batch_to_device(batch, dev), dev))
        return out, [int(x.shape[0]) for x in out['spec']], torch.cat(out['spec']).float().cpu().numpy()

    def finished(s):
        name = f's{s:05d}.npz'
        return s in skip or os.path.exists(os.path.join(shards, name)) or any(os.path.exists(os.path.join(d, name)) for d in a.skip_dir)

    def stopping():
        return (time.time() > deadline or SIG['pending'] or os.path.exists(os.path.join(a.out, 'STOP'))
                or (a.stop_file and os.path.exists(a.stop_file)) or (a.max_shards and done >= a.max_shards))

    for s in todo:
        if finished(s):
            continue
        if stopping():
            break
        if a.claim:
            held = claim(shards, s)
            if held is None:
                continue
            if finished(s):
                os.remove(held)
                held = None
                continue
        rows = st.iloc[s * a.shard_size:(s + 1) * a.shard_size]
        t0 = time.time()
        smiles = rows.smiles.tolist()
        n = len(smiles)
        why = [''] * n
        canon, heavy = [None] * n, np.zeros(n, np.int64)
        G._CANON.clear()
        for i, smi in enumerate(smiles):
            ok, w = G.smiles_ok(smi)
            if ok:
                canon[i], heavy[i] = G._CANON[smi][0], G._CANON[smi][1]
            else:
                why[i] = w or 'rejected'
        valid = sorted((i for i in range(n) if canon[i] is not None), key=lambda i: (heavy[i], canon[i]))
        batches = plan_batches(valid, heavy, a.bs)
        ds = Batches(batches, canon, fcfg, F.el)
        ds_main = _Single(canon, fcfg, F.el)
        dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=a.loaders, worker_init_fn=no_shm if a.loaders else None,
                                         prefetch_factor=a.prefetch if a.loaders else None, collate_fn=lambda x: x, timeout=900 if a.loaders else 0)
        spec = {}
        n_pred = mismatch = 0
        t_gpu = t_wait = t_post = 0.0
        broken = False
        if on_gpu:
            torch.cuda.reset_peak_memory_stats(torch.device(dev))
        try:
            tw = time.time()
            for r in dl:
                t_wait += time.time() - tw
                if stopping() and (SIG['pending'] or time.time() > deadline):
                    broken = True
                    break
                for j, w in r['fail']:
                    why[j] = w
                if r['batch'] is None:
                    tw = time.time()
                    continue
                tg = time.time()
                try:
                    units = [(r, run(r['batch']))]
                except Exception as e:
                    if SIG['pending']:
                        raise
                    units = []
                    if on_gpu:
                        torch.cuda.empty_cache()
                    log(f'shard {s}: batch of {len(r["idx"])} structures failed ({e!r}'[:200] + '); one structure at a time')
                    for j in r['idx']:
                        one = ds_main[j]
                        if one['batch'] is None:
                            why[j] = one['fail'][0][1] if one['fail'] else 'featurise'
                            continue
                        try:
                            units.append((one, run(one['batch'])))
                        except Exception as e1:
                            why[j] = f'predict {e1!r}'[:200]
                            if on_gpu:
                                torch.cuda.empty_cache()
                t_gpu += time.time() - tg
                tp = time.time()
                for u, (out, lens, allspec) in units:
                    off = np.concatenate([[0], np.cumsum(lens)])
                    res = [post_src(allspec[off[k]:off[k + 1]]) for k in range(len(lens))]
                    if a.formulas:
                        tg = time.time()
                        gidx = np.concatenate([off[k] + res[k][2] for k in range(len(lens))]).astype(np.int64)
                        masks = torch.cat(out['frag'])[torch.from_numpy(gidx).to(dev)].cpu().numpy() if len(gidx) else np.zeros((0, 1), bool)
                        t_gpu += time.time() - tg
                        pos = 0
                    for k, (mz, it, src) in enumerate(res):
                        q, c = k // len(CES), k % len(CES)
                        j = u['idx'][q]
                        fids = ion = None
                        if a.formulas:
                            cnt, ion = F.counts(masks[pos:pos + len(src)], src, u['sym'][q], u['hs'][q])
                            pos += len(src)
                            mismatch += int((np.abs(F.mz(cnt, ion) - mz.astype(np.float64)) > 0.01).sum())
                            fids = [F.text(x) for x in cnt]
                        spec[(j, c)] = (mz, it, fids, ion)
                        n_pred += 1
                t_post += time.time() - tp
                tw = time.time()
        except RuntimeError as e:
            if not (SIG['pending'] or time.time() > deadline):
                raise
            log(f'loader stopped by the termination signal: {e!r}'[:200])
            broken = True
        del dl
        if broken:
            log(f'shard {s} left unfinished (stop requested); it is not written')
            break
        ok = np.zeros(n, bool)
        cnt = np.zeros((n, len(CES)), np.uint16)
        mzs, its, fl, ions = [], [], [], []
        for i in range(n):
            for c in range(len(CES)):
                v = spec.get((i, c))
                if v is not None and len(v[0]):
                    cnt[i, c] = len(v[0]); mzs.append(v[0]); its.append(v[1])
                    if a.formulas:
                        fl.extend(v[2]); ions.append(v[3])
            ok[i] = bool(cnt[i].any())
            if not ok[i] and not why[i]:
                why[i] = 'no prediction'
        arrays = dict(pid=rows.pid.to_numpy(np.int64), ok=ok, why=np.array(why, dtype=str), cnt=cnt, ces=np.array(CES, np.float32),
                      mz=np.concatenate(mzs).astype(np.float32) if mzs else np.zeros(0, np.float32),
                      it=np.concatenate(its).astype(np.float32) if its else np.zeros(0, np.float32))
        if a.formulas:
            forms, fid = np.unique(np.array(fl, dtype=str), return_inverse=True) if fl else (np.zeros(0, str), np.zeros(0, np.int64))
            arrays.update(forms=forms, fid=fid.astype(np.int32), ion=np.concatenate(ions).astype(np.int8) if ions else np.zeros(0, np.int8))
        path = os.path.join(shards, f's{s:05d}.npz')
        tmp = path + f'.tmp{os.getpid()}.npz'
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
        done += 1
        if held:
            os.remove(held)
            held = None
        sec = time.time() - t0
        rec = dict(shard=s, worker=a.worker, t=round(time.time(), 1), seconds=round(sec, 2), structures=n, rejected=int((~ok).sum()),
                   predictions=n_pred, pred_per_s=round(n_pred / max(sec, 1e-9), 2), gpu_seconds=round(t_gpu, 2), loader_wait_seconds=round(t_wait, 2),
                   post_seconds=round(t_post, 2), batches=len(batches), bs=a.bs, loaders=a.loaders, peaks=int(cnt.sum()), formula_mismatch=mismatch,
                   device=dev, gpu=gpu, gpu_mem_gb=round(torch.cuda.max_memory_allocated(torch.device(dev)) / 2 ** 30, 3) if on_gpu else 0.0,
                   gpu_reserved_gb=round(torch.cuda.max_memory_reserved(torch.device(dev)) / 2 ** 30, 3) if on_gpu else 0.0,
                   reasons={w: why.count(w) for w in set(why) if w})
        progress.write(json.dumps(rec) + '\n'); progress.flush()
        log(f'shard {s}: {n - rec["rejected"]}/{n} structures, {n_pred} predictions in {sec:.1f} s ({rec["pred_per_s"]}/s; GPU {t_gpu:.1f} s, '
            f'loader wait {t_wait:.1f} s, post {t_post:.1f} s), {rec["gpu_mem_gb"]} GB' + (f', formula mismatches {mismatch}' if a.formulas else ''))
    if held and os.path.exists(held):
        os.remove(held)
    log(f'worker {a.worker} finished: {done} shards written this run')
    return 0


if __name__ == '__main__':
    sys.exit(main())
