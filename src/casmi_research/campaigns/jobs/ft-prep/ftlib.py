"""Provenance: original.

Shared code of the ICEBERG intensity fine-tune jobs: fragment DAGs of the stock generator, stored compactly, and the
intensity model's training forward, which rebuilds exactly the inputs JointModel.predict_mol gives IntenGNN at inference.

DAG shard (npz, one row per unit = structure x collision energy; [M+H]+, instrument token QTOF, threshold 0, 100 nodes):
  key str[U], ce f32[U], nfr i32[U], nat i32[U], ne i32[U], rfv i16[U, F], fbo i64[U + 1] (byte offsets into frg)
  frg u8 (each unit's [nfr, ceil(nat / 8)] bit-packed atom masks, row-major), brk f32, mas f32 [sum nfr], ffv i16[sum nfr, F]
  h u8[sum nat, D] root node features, src i16, dst i16, eind u8 [sum ne] root edges (local node ids)
"""
import glob, os, sys, types
import numpy as np

ADDUCT, INSTR, MAX_NODES = '[M+H]+', 'QTOF', 100
NBINS = 15000
BINS = np.linspace(0, 1500, NBINS)


def read_spectra(data, peaks=False):
    """spectra.npz of casmi26-ft-data as a DataFrame (needs pandas, not pyarrow); with peaks, mz / it as float32 array views."""
    import pandas as pd
    z = np.load(os.path.join(data, 'spectra.npz'))
    d = pd.DataFrame({c: z[c] for c in ('sid', 'ce', 'prec', 'prio')})
    for c in ('key', 'smiles', 'formula', 'split'):
        d[c] = [v.decode() for v in z[c]]
    if peaks:
        o, mz, it = z['off'], z['mz'], z['it']
        d['mz'] = [mz[o[i]:o[i + 1]] for i in range(len(d))]
        d['it'] = [it[o[i]:o[i + 1]] for i in range(len(d))]
    return d


def setup(pkg, site, device='cpu', threads=0):
    """ice_runner environment (shim, ms_pred, site with RDKit 2025.03) and the stock JointModel, eval mode, speed patches."""
    sys.path.insert(0, os.path.abspath(pkg))
    import ice_runner as R
    log = R.Log()
    R.setup_env(types.SimpleNamespace(pkg=pkg, site=site, any_rdkit=os.environ.get('FT_ANY_RDKIT') == '1'), log)
    import torch
    if threads:
        torch.set_num_threads(threads)
    return R, log, R.load_model(os.path.abspath(pkg), device, log)


def canonical(smi):
    import ms_pred.common as common
    return common.smiles_from_inchi(common.inchi_from_smiles(common.rm_stereo(smi)))


def generate(gen, roots, ces, device):
    """Stock generator on canonical roots -> list of per-unit dicts of numpy arrays (None on an empty DAG)."""
    import torch, dgl
    n = len(roots)
    with torch.no_grad():
        fp, rr = gen.predict_mol(root_smi=roots, collision_eng=[float(c) for c in ces], precursor_mz=[0.0] * n, adduct=[ADDUCT] * n,
                                 instrument=[INSTR] * n, threshold=0.0, device=device, max_nodes=MAX_NODES, canonical_root_smi=True)
    graphs = dgl.unbatch(rr)
    out = []
    for i in range(n):
        k, a = int(fp['nfrags'][i]), int(fp['natoms'][i])
        g = graphs[i]
        if k == 0:
            out.append(None); continue
        s, d = g.edges()
        out.append(dict(nfr=k, nat=a, frg=np.packbits(fp['frags'][i, :k, :a].cpu().numpy(), axis=1),
                        brk=fp['brokens'][i, :k].float().cpu().numpy(), mas=fp['masses_no_adduct'][i, :k].float().cpu().numpy(),
                        ffv=fp['frag_form_vecs'][i, :k].round().cpu().numpy().astype(np.int16),
                        rfv=fp['root_form_vec'][i].round().cpu().numpy().astype(np.int16),
                        h=g.ndata['h'].round().cpu().numpy().astype(np.uint8), src=s.cpu().numpy().astype(np.int16),
                        dst=d.cpu().numpy().astype(np.int16), eind=g.edata['e_ind'].cpu().numpy().astype(np.uint8)))
    return out


def save_shard(path, keys, ces, units):
    fbo = np.concatenate([[0], np.cumsum([u['frg'].size for u in units])]).astype(np.int64)
    cat = lambda f, dt: np.concatenate([u[f].reshape(-1) if f == 'frg' else u[f] for u in units]).astype(dt)
    tmp = path + f'.tmp{os.getpid()}.npz'
    np.savez_compressed(tmp, key=np.array(keys), ce=np.array(ces, np.float32), nfr=np.array([u['nfr'] for u in units], np.int32),
                        nat=np.array([u['nat'] for u in units], np.int32), ne=np.array([len(u['src']) for u in units], np.int32),
                        rfv=np.stack([u['rfv'] for u in units]), fbo=fbo, frg=cat('frg', np.uint8), brk=cat('brk', np.float32),
                        mas=cat('mas', np.float32), ffv=np.concatenate([u['ffv'] for u in units]), h=np.concatenate([u['h'] for u in units]),
                        src=cat('src', np.int16), dst=cat('dst', np.int16), eind=cat('eind', np.uint8))
    os.replace(tmp, path)


class Dags:
    """All DAG shards of a folder in memory; unit index by (key, ce)."""

    def __init__(self, folder):
        parts = [dict(np.load(p)) for p in sorted(glob.glob(os.path.join(folder, 'd*.npz')))]
        assert parts, f'no DAG shards in {folder}'
        cat = lambda f: np.concatenate([p[f] for p in parts])
        self.key, self.ce, self.nfr, self.nat, self.ne, self.rfv = (cat(f) for f in ('key', 'ce', 'nfr', 'nat', 'ne', 'rfv'))
        self.frg, self.brk, self.mas, self.ffv, self.h, self.src, self.dst, self.eind = (cat(f) for f in ('frg', 'brk', 'mas', 'ffv', 'h', 'src', 'dst', 'eind'))
        shift, fbo = 0, []
        for p in parts:
            fbo.append(p['fbo'][:-1] + shift); shift += int(p['fbo'][-1])
        self.fbo = np.concatenate(fbo + [[shift]])
        self.fo = np.concatenate([[0], np.cumsum(self.nfr)]); self.ao = np.concatenate([[0], np.cumsum(self.nat)])
        self.eo = np.concatenate([[0], np.cumsum(self.ne)])
        self.index = {(k, float(c)): i for i, (k, c) in enumerate(zip(self.key.tolist(), self.ce.tolist()))}

    def __len__(self):
        return len(self.key)

    def unit(self, i):
        k, a = int(self.nfr[i]), int(self.nat[i])
        frg = np.unpackbits(self.frg[self.fbo[i]:self.fbo[i + 1]].reshape(k, -1), axis=1, count=a).astype(bool)
        f, e, n = slice(self.fo[i], self.fo[i + 1]), slice(self.eo[i], self.eo[i + 1]), slice(self.ao[i], self.ao[i + 1])
        return dict(nfr=k, nat=a, frg=frg, brk=self.brk[f], mas=self.mas[f], ffv=self.ffv[f], rfv=self.rfv[i], ce=float(self.ce[i]),
                    h=self.h[n], src=self.src[e], dst=self.dst[e], eind=self.eind[e])


def target(mz, it):
    """ms-pred intensity target: sqrt of base-scaled intensities, 50 most intense, > 0.001, max per 0.1 Da bin (TreeProcessor)."""
    it = np.sqrt(np.asarray(it, np.float64) / max(float(np.max(it)), 1e-12))
    o = np.argsort(it)[::-1][:50]
    mz, it = np.asarray(mz, np.float64)[o], it[o]
    keep = it > 0.001
    b = np.clip(np.digitize(mz[keep], BINS), 0, NBINS - 1)
    out = np.zeros(NBINS, np.float32)
    np.maximum.at(out, b, it[keep].astype(np.float32))
    return out


def collate(units, targets=None):
    """Per-unit dicts -> CPU batch tensors (root graphs built as dgl_featurize does)."""
    import torch, dgl
    from ms_pred.magma.fragmentation import MAX_BONDS
    eye = torch.eye(MAX_BONDS)
    graphs = []
    for u in units:
        g = dgl.graph((torch.from_numpy(u['src'].astype(np.int64)), torch.from_numpy(u['dst'].astype(np.int64))), num_nodes=u['nat'])
        g.ndata['h'] = torch.from_numpy(u['h'].astype(np.float32))
        g.ndata['n_id'] = torch.arange(u['nat'], dtype=torch.long)
        ei = torch.from_numpy(u['eind'].astype(np.int64))
        g.edata['e'] = eye[ei]
        g.edata['e_ind'] = ei
        graphs.append(g)
    B, K, A, F = len(units), max(u['nfr'] for u in units), max(u['nat'] for u in units), units[0]['ffv'].shape[1]
    frags, brk, mas, ffv = torch.zeros(B, K, A, dtype=torch.bool), torch.zeros(B, K), torch.zeros(B, K), torch.zeros(B, K, F)
    for i, u in enumerate(units):
        k, a = u['nfr'], u['nat']
        frags[i, :k, :a] = torch.from_numpy(u['frg']); brk[i, :k] = torch.from_numpy(u['brk'])
        mas[i, :k] = torch.from_numpy(u['mas']); ffv[i, :k] = torch.from_numpy(u['ffv'].astype(np.float32))
    b = dict(roots=dgl.batch(graphs), frags=frags, brokens=brk, masses=mas, ffv=ffv,
             rfv=torch.from_numpy(np.stack([u['rfv'] for u in units]).astype(np.float32)),
             natoms=torch.tensor([u['nat'] for u in units]), nfrags=torch.tensor([u['nfr'] for u in units]),
             ce=torch.tensor([u['ce'] for u in units], dtype=torch.float32))
    if targets is not None:
        b['targ'] = torch.from_numpy(np.stack(targets))
    return b


def to_device(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


def inten_forward(inten, b, dev):
    """= JointModel.predict_mol from the generator output on, with gradients: binned prediction [B, NBINS]."""
    import torch
    import ms_pred.common as common
    from ms_pred import nn_utils
    from ms_pred.magma.fragmentation import FRAGMENT_ENGINE_PARAMS
    mbb = FRAGMENT_ENGINE_PARAMS['max_broken_bonds']
    num_frags = b['nfrags']
    B = len(num_frags)
    max_nfrags = torch.max(num_frags)
    ind_maps = torch.arange(B, device=dev).repeat_interleave(num_frags)
    rep_roots, _, __ = nn_utils.slice_batched_graph(b['roots'], ind_maps)
    frag_mask = nn_utils.pack_padded_tensor(b['frags'], num_frags)
    frag_graphs = nn_utils.batched_mask_subgraph(rep_roots, nn_utils.pack_padded_tensor(frag_mask, b['natoms'].repeat_interleave(num_frags)),
                                                 frag_mask.sum(dim=-1))
    broken_bonds = b['brokens']
    nhs = b['ffv'][:, :, common.element_to_ind['H']]
    max_add_hs = broken_bonds[:, :max_nfrags]
    max_remove_hs = torch.min(broken_bonds, nhs)[:, :max_nfrags]
    adduct = [ADDUCT] * B
    mass_offset = torch.tensor([(common.ion2mass[a], -common.ELECTRON_MASS) if common.is_positive_adduct(a[-1]) else
                                (common.ion2mass[a], common.ELECTRON_MASS) for a in adduct], device=dev)[:, :, None] + \
        (torch.arange(mbb * 2 + 1, device=dev)[None, None, :] - mbb) * common.CHEM_MASSES[common.element_to_ind['H']].item()
    masses = b['masses'][:, :max_nfrags, None, None] + mass_offset[:, None, :, :]
    to_tensor = lambda x: torch.tensor(x, device=dev, dtype=torch.float)
    out = inten.forward(frag_graphs, b['roots'], ind_maps, num_frags, broken=broken_bonds, collision_engs=b['ce'],
                        precursor_mzs=to_tensor([0.0] * B), adducts=to_tensor([common.ion2onehot_pos[a] for a in adduct]),
                        instruments=to_tensor([common.instrument2onehot_pos[INSTR]] * B), max_add_hs=max_add_hs, max_remove_hs=max_remove_hs,
                        masses=masses, root_forms=b['rfv'], frag_forms=b['ffv'][:, :max_nfrags])
    return out['output_binned'][:, 0, :]
