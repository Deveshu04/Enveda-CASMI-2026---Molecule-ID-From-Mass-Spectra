"""Provenance: original.

Ranker of the isomer re-judge (docs/05-isomer-rejudge-ranker.md "Ranker", REJUDGE-PLAN.md Task 7), trained in a Kaggle CPU kernel
(src/casmi_research/rejudge/build_train_kernel.py) on the uploads of the slot-1 A100 jobs.

    python train_ranker.py --inputs <root> [--trainset O/S] [--fpnet ..] [--ice ..] [--gl ..] [--cssm ..] --out <dir>
                           [--campaign ID | fpnet=ID,ice=ID,gl=ID,cssm=ID] [--slug casmi26-rejudge-model] [--kernel O/S] [--dress]

Inputs: each one is the folder named by its dataset slug (owner/slug, no version suffix: Kaggle mounts the latest version)
under --inputs (nested folders allowed) that holds its marker file: casmi26-rejudge-trainset (molecules.json; also cands.csv),
and the uploads of rj-fpnet (items.json; fpnet.csv, molecules.csv, RESULT.json), rj-ice (ice.json), rj-gl (gl.json) and rj-cssm
(cssm.csv, molecules.csv, RESULT.json), each upload with its _upload.json. --campaign ties the uploads to A100 campaigns: one
id for all four, or one per upload (a job resumed in slot 2 uploads under the slot-2 campaign); without it the four must share one.
Refused (message "REFUSED", exit code 1, nothing written): an input named with a version suffix, found zero or several times;
an upload without _upload.json; an upload whose campaign is not the one named for it (or, without --campaign, mixed campaigns);
rj-cssm scored another items.json (RESULT items_sha256); a simulator or CSSM output naming a molecule or candidate that
items.json does not have; a molecule of items.json missing from the training set, with other spectra there, without its truth
among the kept candidates, or whose fold_identity (rj-fpnet molecules.csv) or, for the molecules rj-cssm finished (a deadline
stop leaves the others out, with NaN cssm), fold_scaffold (rj-cssm molecules.csv) differs from the training set's (a rebuilt
training set is not tied to the campaign); fpnet.csv rows missing from cands.csv; a proxy
leader outside the kept set; no rdkit and no rdkit wheel for this Python mounted.

Table: one row per kept candidate (items.json `cands`, ruling R2) of each molecule with spectra; features
rejudge_features.assemble over the raw cssm, fpnet, gl and ice, with target mass = median over the molecule's spectra of
prec - 1.007276 (R9). fpnet and cssm are read back to the float32 values the jobs computed. truth: the candidate equal to the
molecule's SMILES. Proxy leader (R7): the first candidate by the channel score fpnet_z + 0.25 * doc_z, z within the molecule
over all its candidates with a finite FPNet score, in fpnet.csv order, doc from cands.csv (the truth's row, else the first one
per SMILES), exactly as rj-fpnet chose the kept set; the truth's rank by it is checked against molecules.csv truth_rank
(rank_mismatch). Forced molecules (truth_rank > n_keep, or empty) are not trained on and their truth row is removed before
assemble, as at test where the truth is outside the list, so a firing there counts as wrong (R11). Molecules without spectra
or without a finite FPNet score are left out.

mass_ppm (R9): the truth's |mass_ppm| is reported per half (enveda-180, other libraries); if it is within 0.5 ppm for more
than half of the other-library molecules (theoretical precursors), both variants train without mass_ppm.

Variants: full (FEATURES) and nosim (without SIM_FEATURES). Ranker: LightGBM lambdarank (PARAMS), label truth, one group per
molecule; fit_oof gives out-of-fold scores over fold_scaffold (the boosters predicting a fold never saw it nor any forced
molecule), then one booster per variant on all trainable molecules is saved.
Cut table (cut_table), per margin m of a 0.05 grid: a molecule fires when its best other candidate's OOF score exceeds the
proxy leader's by at least m and by more than 0; fires, coverage (fires / molecules), right (firings whose challenger is the
truth), precision (right / fires), wilson95 (Wilson 95% lower bound of precision), flips (firings on molecules whose proxy
leader is the truth), flip_right (flips / those molecules). Cuts (cuts): the smallest margins with precision >= 0.90 and >= 0.95
among those with at least MIN_FIRES (20) firings (null when none).

Output in --out: model_full_f<k>.txt, model_nosim_f<k>.txt (the fold boosters behind the OOF scores, k = the held-out
scaffold fold; ruling R24: the cuts are on their scale, so a test candidate is scored with the mean of the five, which can only
shrink margins), model_full.txt, model_nosim.txt (one booster on all trainable molecules, for reference); feature names = the
variant's columns; cuts.json {variant: {"90", "95", "coverage", "flip_right", "precision", "fires", "wilson95", "min_fires",
"features", "scale": "oof", "folds"}}; oof_table.csv (variant, margin, fires, coverage, right, precision, wilson95, flips,
flip_right, molecules, right_leaders); oof_scores.csv (mid, smiles, lib, fold_scaffold, truth, proxy_leader, train, oof_full,
oof_nosim); selftest.json (3 trainable molecules with spectra, item spectra, folds, target mass, kept candidates, raw features,
the all-molecule boosters' scores and the mean of the fold boosters' scores, R3); summary.json; _source.json (dress flag,
campaign label and per-upload campaigns found, --campaign as given, per input the requested slug, _upload.json, RESULT and
molecules counted, code sha256); README.md; dataset-metadata.json.
"""
import argparse, glob, hashlib, json, os, subprocess, sys, time, zlib
from collections import Counter
import numpy as np, pandas as pd


class Refused(Exception):
    pass


def rdkit_wheel(root):
    """The first rdkit wheel for this Python (cpXY) under root."""
    tag = 'cp%d%d' % sys.version_info[:2]
    hits = sorted(w for w in glob.glob(os.path.join(root, '**', 'rdkit-*.whl'), recursive=True) if f'-{tag}-' in os.path.basename(w))
    if not hits:
        raise Refused(f'rdkit is not installed and no rdkit wheel for {tag} is mounted under {root} (attach metric/rdkit-2026-3-3-wheel)')
    return hits[0]


try:
    import rdkit
except ImportError:
    try:
        whl = rdkit_wheel('/kaggle/input')
    except Refused as e:
        sys.exit(f'REFUSED: {e}')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', whl], check=True)
    import rdkit
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rejudge_features import FEATURES, RAW, SIM_FEATURES, assemble

PARAMS = dict(objective='lambdarank', num_leaves=31, learning_rate=0.05, n_estimators=400, min_child_samples=20, random_state=0,
              deterministic=True, force_row_wise=True, verbosity=-1)
DOC_W, PROTON, STEP, PPM_TIGHT = 0.25, 1.007276, 0.05, 0.5
TARGETS = {'90': 0.90, '95': 0.95}
STEP6 = dict(coverage=0.03, flip_right=0.05)
JOBS = ('fpnet', 'ice', 'gl', 'cssm')
MARKERS = dict(trainset='molecules.json', fpnet='items.json', ice='ice.json', gl='gl.json', cssm='cssm.csv')
DEFAULTS = {k: 'your-username/casmi26-rejudge-' + k for k in MARKERS}
ENVEDA = 'enveda-180'
MIN_FIRES, Z95 = 20, 1.959963984540054


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def crc(s):
    return zlib.crc32(s.encode())


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def load_json(path):
    with open(path) as f:
        return json.load(f)


def dump_json(path, obj, indent=None):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=indent)


def num(x):
    """JSON value of a number: int, float, or None for NaN/inf/None."""
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    x = float(x)
    return x if np.isfinite(x) else None


def f32(values):
    """CSV numbers back to the float32 values a job wrote with %.9g, as float64."""
    return pd.to_numeric(pd.Series(values), errors='coerce').to_numpy(np.float64).astype(np.float32).astype(np.float64)


def zscore(v):
    return (v - v.mean()) / (v.std() + 1e-12)


def channel(fp, doc):
    """Channel score of rj-fpnet's `select`: fpnet_z + 0.25 * doc_z over the candidates with a finite FPNet score, -inf for
    the others."""
    fp, doc = np.asarray(fp, np.float64), np.asarray(doc, np.float64)
    ok = np.isfinite(fp)
    ch = np.full(len(fp), -np.inf)
    if ok.any():
        ch[ok] = zscore(fp[ok]) + DOC_W * zscore(doc[ok])
    return ch


def locate(root, specs):
    """{name: folder} of each input `owner/slug` under `root`: the one folder named slug that holds the marker. A version suffix
    is refused: Kaggle mounts the latest version whatever the kernel names."""
    dirs = {}
    for k, spec in specs.items():
        p = spec.split('/')
        if len(p) != 2 or not all(p):
            raise Refused(f'{k}: {spec!r} is not owner/slug (no version suffix: Kaggle mounts the latest version; --campaign selects the slot)')
        slug = p[1]
        hits = sorted(set(glob.glob(os.path.join(root, '**', slug, '**', MARKERS[k]), recursive=True)))
        if len(hits) != 1:
            raise Refused(f'{k}: {len(hits)} copies of {slug}/**/{MARKERS[k]} under {root}: {hits[:4]}')
        dirs[k] = os.path.dirname(hits[0])
    return dirs


def parse_campaign(spec):
    """--campaign: None, one id for the four uploads, or one per upload 'fpnet=<id>,ice=<id>,gl=<id>,cssm=<id>' (all four, each
    once), e.g. a job resumed in slot 2 that uploaded under the slot-2 campaign. Returns {upload: id} or None."""
    if spec is None:
        return None
    if '=' not in spec:
        if not spec or ',' in spec:
            raise ValueError(f'--campaign {spec!r}: one id, or fpnet=<id>,ice=<id>,gl=<id>,cssm=<id>')
        return {k: spec for k in JOBS}
    pairs = [p.split('=', 1) for p in spec.split(',')]
    if any(len(p) != 2 for p in pairs) or sorted(k for k, _ in pairs) != sorted(JOBS) or not all(v for _, v in pairs):
        raise ValueError(f'--campaign {spec!r}: name each of {", ".join(JOBS)} once, with an id')
    return dict(pairs)


def campaign_label(camps):
    """The one id when all uploads share it, else 'fpnet=<id>,ice=<id>,gl=<id>,cssm=<id>'."""
    ids = set(camps.values())
    return ids.pop() if len(ids) == 1 else ','.join(f'{k}={camps[k]}' for k in JOBS)


def check_campaigns(uploads, expected=None):
    """{upload: campaign id} of the four uploads' _upload.json. Refused when one is missing; without `expected`, when they differ;
    with it (an id, or {upload: id} / its string form), when an upload's campaign is not the one named for it."""
    camps = {k: (uploads.get(k) or {}).get('campaign') for k in JOBS}
    if None in camps.values():
        raise Refused(f'inputs without a campaign: {camps}')
    if expected is None:
        if len(set(camps.values())) != 1:
            raise Refused(f'inputs from mixed campaigns: {camps}; name each one with --campaign fpnet=<id>,ice=<id>,gl=<id>,cssm=<id>')
        return camps
    want = parse_campaign(expected) if isinstance(expected, str) else expected
    bad = {k: (camps[k], want.get(k)) for k in JOBS if camps[k] != want.get(k)}
    if bad:
        raise Refused(f'inputs from other campaigns than expected (found, expected): {bad}')
    return camps


def read_csv(path, value, mids=None):
    parts = [c if mids is None else c[c.mid.isin(mids)] for c in
             pd.read_csv(path, keep_default_na=False, na_values={value: ['']}, dtype={'mid': str, 'smiles': str}, chunksize=500_000)]
    return pd.concat(parts, ignore_index=True)


def load(dirs, campaign=None):
    """The inputs, checked against each other and against the expected campaign (see the module docstring for what is
    refused)."""
    uploads = {}
    for k in JOBS:
        p = os.path.join(dirs[k], '_upload.json')
        if not os.path.exists(p):
            raise Refused(f'{k}: no _upload.json in {dirs[k]}')
        uploads[k] = load_json(p)
    campaigns = check_campaigns(uploads, campaign)
    results = {k: load_json(os.path.join(dirs[k], 'RESULT.json')) if os.path.exists(os.path.join(dirs[k], 'RESULT.json')) else {} for k in JOBS}
    if 'n_keep' not in results['fpnet']:
        raise Refused('fpnet: RESULT.json without n_keep')
    items_path = os.path.join(dirs['fpnet'], 'items.json')
    items, items_sha = load_json(items_path), sha256(items_path)
    if results['cssm'].get('items_sha256') != items_sha:
        raise Refused(f'cssm scored items.json {results["cssm"].get("items_sha256")}, the fpnet input holds {items_sha}')
    trainset = load_json(os.path.join(dirs['trainset'], 'molecules.json'))
    by = {m['mid']: m for m in trainset}
    kept = {x['mid']: x['cands'] for x in items}
    for x in items:
        m = by.get(x['mid'])
        if m is None:
            raise Refused(f'{x["mid"]} of items.json is not in the training set {dirs["trainset"]}')
        if [(s['prec'], s['mz']) for s in m['spectra']] != [(s['prec'], s['mz']) for s in x['spectra']]:
            raise Refused(f'{x["mid"]}: spectra of items.json differ from the training set')
        if m['smiles'] not in x['cands']:
            raise Refused(f'{x["mid"]}: truth not among the kept candidates')
    sims = {k: load_json(os.path.join(dirs[k], k + '.json')) for k in ('ice', 'gl')}
    for k, s in sims.items():
        bad = [m for m, v in s.items() if m not in kept or set(v) != set(kept[m])]
        if bad:
            raise Refused(f'{k}.json: molecules or candidates other than items.json: {bad[:5]}')
    cssm = read_csv(os.path.join(dirs['cssm'], 'cssm.csv'), 'cssm')
    pairs = {(m, s) for m, c in kept.items() for s in c}
    bad = [p for p in zip(cssm.mid, cssm.smiles) if p not in pairs]
    if bad:
        raise Refused(f'cssm.csv: candidates other than items.json: {bad[:5]}')
    fpm = pd.read_csv(os.path.join(dirs['fpnet'], 'molecules.csv'), dtype={'mid': str})
    csm = pd.read_csv(os.path.join(dirs['cssm'], 'molecules.csv'), dtype={'mid': str})
    for name, job, frame, partial in (('fold_identity', 'fpnet', fpm, False), ('fold_scaffold', 'cssm', csm, True)):
        used = dict(zip(frame.mid, pd.to_numeric(frame[name], errors='coerce')))
        bad = [x['mid'] for x in items if not (partial and x['mid'] not in used) and not used.get(x['mid'], np.nan) == int(by[x['mid']][name])]
        if bad:
            raise Refused(f'{name} of the training set differs from (or is missing in) rj-{job} molecules.csv for {len(bad)} molecules: {bad[:5]}')
    mids = set(kept)
    return dict(dirs=dirs, uploads=uploads, results=results, campaigns=campaigns, campaign=campaign_label(campaigns), items=items,
                items_sha256=items_sha, trainset=trainset, mols=[by[x['mid']] for x in items], n_keep=int(results['fpnet']['n_keep']), sims=sims,
                cssm=cssm, fpm=fpm, fp=read_csv(os.path.join(dirs['fpnet'], 'fpnet.csv'), 'fpnet', mids),
                cands=read_csv(os.path.join(dirs['trainset'], 'cands.csv'), 'doc', mids)[['mid', 'smiles', 'src', 'doc']])


def table(inp):
    """(rows of the kept candidates with FEATURES, truth, proxy_leader, train, fold_scaffold, fold_identity, lib; counts)."""
    n_keep = inp['n_keep']
    c = inp['cands']
    c = c.assign(doc=np.nan_to_num(pd.to_numeric(c.doc, errors='coerce').to_numpy(np.float64)))
    c = c.sort_values('src', key=lambda s: s != 0, kind='stable').drop_duplicates(['mid', 'smiles']).sort_index()
    fp = inp['fp'].assign(fpnet=lambda d: f32(d.fpnet)).merge(c[['mid', 'smiles', 'doc']], how='left', on=['mid', 'smiles'],
                                                                   validate='one_to_one')
    if fp.doc.isna().any():
        raise Refused(f'{int(fp.doc.isna().sum())} fpnet.csv rows missing from cands.csv')
    rows = fp.groupby('mid', sort=False).indices
    rank = dict(zip(inp['fpm'].mid, pd.to_numeric(inp['fpm'].truth_rank, errors='coerce')))
    cs = {m: dict(zip(g.smiles, f32(g.cssm))) for m, g in inp['cssm'].groupby('mid', sort=False)}
    sims = inp['sims']
    parts, stats, truth_ppm, target_of = [], Counter(), {}, {}
    for m, x in zip(inp['mols'], inp['items']):
        mid, truth = m['mid'], m['smiles']
        if not m['spectra']:
            stats['no_spectra'] += 1
            continue
        if mid not in rows:
            raise Refused(f'{mid}: no rows in fpnet.csv')
        g = fp.iloc[rows[mid]]
        smi = g.smiles.to_numpy()
        ch = channel(g.fpnet.to_numpy(), g.doc.to_numpy())
        if not np.isfinite(ch).any():
            stats['unscored'] += 1
            continue
        leader = smi[int(np.argmax(ch))]
        ti = np.flatnonzero(smi == truth)
        mine = float(1 + (ch > ch[ti[0]]).sum()) if len(ti) and np.isfinite(ch[ti[0]]) else np.nan
        r = float(rank.get(mid, np.nan))
        if not (np.isnan(r) and np.isnan(mine)) and r != mine:
            stats['rank_mismatch'] += 1
        forced = not r <= n_keep
        target = float(np.median([s['prec'] for s in m['spectra']])) - PROTON
        target_of[mid] = target
        truth_ppm[mid] = 1e6 * (m['mass'] - target) / target
        smiles = [s for s in x['cands'] if not (forced and s == truth)]
        if leader not in smiles:
            raise Refused(f'{mid}: proxy leader {leader} not among the kept candidates')
        fpv, cv = dict(zip(smi, g.fpnet.to_numpy())), cs.get(mid, {})
        raw = dict(cssm=[cv.get(s, np.nan) for s in smiles], fpnet=[fpv.get(s, np.nan) for s in smiles],
                   **{k: [np.nan if sims[k].get(mid, {}).get(s) is None else sims[k][mid][s] for s in smiles] for k in ('gl', 'ice')})
        f = assemble(mid, smiles, raw, target)
        f['truth'], f['proxy_leader'] = f.smiles.to_numpy() == truth, f.smiles.to_numpy() == leader
        f['train'], f['fold_scaffold'], f['fold_identity'], f['lib'] = not forced, int(m['fold_scaffold']), int(m['fold_identity']), m['lib']
        parts.append(f)
        stats['forced' if forced else 'trainable'] += 1
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=['mid', 'smiles'] + FEATURES)
    info = dict(molecules=len(inp['items']), no_spectra=stats['no_spectra'], unscored=stats['unscored'], forced=stats['forced'],
                trainable=stats['trainable'], rank_mismatch=stats['rank_mismatch'], n_keep=n_keep, campaign=inp['campaign'], rows=len(df),
                raw_finite={k: round(float(np.isfinite(df[k].to_numpy(np.float64)).mean()), 6) if len(df) else 0.0 for k in RAW},
                truth_ppm=truth_ppm, target=target_of)
    return df, info


def mass_rule(lib, ppm):
    """R9: the truth's |mass_ppm| per half; drop = within PPM_TIGHT for more than half of the other-library molecules."""
    lib, ppm = np.asarray(lib, object), np.abs(np.asarray(ppm, np.float64))
    out = {}
    for h, sel in ((ENVEDA, lib == ENVEDA), ('other', lib != ENVEDA)):
        v = ppm[sel]
        out[h] = dict(molecules=int(sel.sum()), median_abs_ppm=float(np.median(v)) if len(v) else None,
                      **{'within_0.5ppm': float(np.mean(v <= PPM_TIGHT)) if len(v) else None})
    out['drop'] = bool(out['other']['molecules'] and out['other']['within_0.5ppm'] > 0.5)
    return out


def _fit(df, cols):
    import lightgbm as lgb
    d = df.iloc[np.argsort(pd.factorize(df.mid)[0], kind='stable')]
    m = lgb.LGBMRanker(**PARAMS, n_jobs=os.cpu_count() or 1)
    m.fit(d[cols].astype(np.float64), d.truth.to_numpy(bool).astype(int), group=d.groupby('mid', sort=False).size().to_numpy())
    return m.booster_


def fit_oof(df, cols, boosters=None):
    """Out-of-fold lambdarank scores, row-aligned with df: the rows of fold k (fold_scaffold) are scored by a booster trained on
    the other folds' rows with `train` (all rows when df has no `train` column). NaN where a fold has nothing to train on.
    `boosters`, when a dict, receives {k: booster of fold k}."""
    df = df.reset_index(drop=True)
    train = df['train'].to_numpy(bool) if 'train' in df else np.ones(len(df), bool)
    fold = df.fold_scaffold.to_numpy()
    oof = np.full(len(df), np.nan)
    for k in np.unique(fold):
        test, fit = fold == k, train & (fold != k)
        if fit.any():
            b = _fit(df[fit], cols)
            oof[test] = b.predict(df.loc[test, cols].astype(np.float64))
            if boosters is not None:
                boosters[int(k)] = b
    return oof


def top1(df, scores):
    """Share of molecules whose highest-scoring row (first on ties) is the truth."""
    d = pd.DataFrame({'mid': df.mid.to_numpy(), 's': np.asarray(scores, np.float64), 't': df.truth.to_numpy(bool)})
    return float(d.sort_values('s', ascending=False, kind='stable').drop_duplicates('mid').t.mean())


def per_molecule(df, scores, leader_col):
    """Per molecule: leader score and rightness, best other candidate's (first on ties) score and rightness, margin."""
    d = pd.DataFrame({'mid': df.mid.to_numpy(), 's': np.asarray(scores, np.float64), 't': df.truth.to_numpy(bool), 'l': df[leader_col].to_numpy(bool)})
    lead = d[d.l].set_index('mid')
    if not lead.index.is_unique or set(lead.index) != set(d.mid):
        raise ValueError(f'{leader_col}: not exactly one proxy leader per molecule')
    ch = d[~d.l].sort_values('s', ascending=False, kind='stable').drop_duplicates('mid').set_index('mid')
    m = pd.DataFrame({'lead': lead.s, 'lead_right': lead.t}).join(pd.DataFrame({'chal': ch.s, 'chal_right': ch.t}))
    m['chal_right'] = m.chal_right.astype('boolean').fillna(False).astype(bool)
    m['margin'] = (m.chal - m.lead).fillna(-np.inf)
    return m


def cut_table(df, oof, leader_col):
    """Firings against the proxy leader per margin of a STEP grid from 0 to one step past the largest margin."""
    m = per_molecule(df, oof, leader_col)
    top = max(float(m.margin.max()), 0.0) if len(m) else 0.0
    grid = np.round(np.arange(int(np.floor(top / STEP + 1e-9)) + 2) * STEP, 6)
    mg, cr, lr = m.margin.to_numpy(), m.chal_right.to_numpy(bool), m.lead_right.to_numpy(bool)
    n, n_right = len(m), int(lr.sum())
    rows = []
    for g in grid:
        f = (mg >= g) & (mg > 0)
        fires, right, flips = int(f.sum()), int((f & cr).sum()), int((f & lr).sum())
        rows.append(dict(margin=float(g), fires=fires, coverage=fires / n if n else np.nan, right=right, precision=right / fires if fires else np.nan,
                         wilson95=np.nan if fires == 0 else wilson(right, fires), flips=flips, flip_right=flips / n_right if n_right else np.nan,
                         molecules=n, right_leaders=n_right))
    return pd.DataFrame(rows)


def wilson(k, n, z=Z95):
    """Lower bound of the Wilson 95% interval of k successes in n trials; None for n = 0."""
    if not n:
        return None
    p = k / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def cuts(table, min_fires=MIN_FIRES):
    """{"90": smallest margin with precision >= 0.90 and at least min_fires firings, "95": the same at 0.95 (None when none), and
    per cut its coverage, flip_right, precision, fires and wilson95 (the Wilson 95% lower bound of its precision)}. Firings fall
    as the margin grows, so this is the smallest margin reaching the precision, kept only if it still fires min_fires times."""
    out, enough = {}, table.fires.to_numpy() >= min_fires
    for name, p in TARGETS.items():
        hit = table.margin[enough & (table.precision.to_numpy(np.float64) >= p)]
        out[name] = float(hit.min()) if len(hit) else None
    for col in ('coverage', 'flip_right', 'precision', 'fires', 'wilson95'):
        out[col] = {name: None if out[name] is None else num(table.loc[table.margin == out[name], col].iloc[0]) for name in TARGETS}
    out['min_fires'] = min_fires
    return out


def step6(table):
    """Rows where the Step-6 rule holds (coverage >= 3%, flip_right <= 5%): count, margin range and the widest one."""
    ok = table[(table.coverage >= STEP6['coverage']) & (table.flip_right <= STEP6['flip_right'])]
    if not len(ok):
        return dict(margins=0)
    b = ok.loc[ok.coverage.idxmax()]
    return dict(margins=len(ok), lo=float(ok.margin.min()), hi=float(ok.margin.max()), widest=dict(margin=float(b.margin), coverage=num(b.coverage),
                flip_right=num(b.flip_right), precision=num(b.precision)))


def by_half(df, oof, margin):
    """Firings at one margin per half (enveda-180, other)."""
    out = {}
    for h, sel in ((ENVEDA, df.lib.to_numpy() == ENVEDA), ('other', df.lib.to_numpy() != ENVEDA)):
        if not sel.any():
            continue
        m = per_molecule(df[sel], oof[sel], 'proxy_leader')
        f = (m.margin >= margin) & (m.margin > 0)
        fires, nr = int(f.sum()), int(m.lead_right.sum())
        out[h] = dict(molecules=len(m), fires=fires, coverage=num(fires / len(m)), precision=num((f & m.chal_right).sum() / fires) if fires else None,
                      flip_right=num((f & m.lead_right).sum() / nr) if nr else None)
    return out


def fold_mean(folds, x):
    """Mean of the fold boosters' scores (the scale of the cuts, ruling R24)."""
    return np.mean([b.predict(x) for _, b in sorted(folds.items())], axis=0)


def selftest(inp, df, info, boosters, folds, cols, n=3):
    """R3: n trainable molecules in the order fewest missing raw values, then crc32(mid): the first of each half, then the next."""
    t = df[df.train]
    miss = t.groupby('mid', sort=False)[RAW].apply(lambda g: int(g.isna().to_numpy().sum()))
    order = sorted(miss.index, key=lambda m: (miss[m], crc(m)))
    mol, item = {m['mid']: m for m in inp['mols']}, {x['mid']: x for x in inp['items']}
    pick = [m for m in (next((m for m in order if (mol[m]['lib'] == ENVEDA) == e), None) for e in (True, False)) if m is not None][:n]
    pick += [m for m in order if m not in pick][:n - len(pick)]
    out = []
    for mid in pick:
        m, r = mol[mid], df[df.mid == mid]
        out.append(dict(mid=mid, key14=m['key14'], lib=m['lib'], truth=m['smiles'], fold_scaffold=int(m['fold_scaffold']),
                        fold_identity=int(m['fold_identity']), target_mass=info['target'][mid], spectra=m['spectra'],
                        item_spectra=item[mid]['spectra'], smiles=r.smiles.tolist(), raw={k: [num(v) for v in r[k]] for k in RAW},
                        pred={v: [num(p) for p in b.predict(r[cols[v]].astype(np.float64))] for v, b in boosters.items()},
                        pred_fold_mean={v: [num(p) for p in fold_mean(f, r[cols[v]].astype(np.float64))] for v, f in folds.items()}))
    return dict(rule='trainable molecules ordered by missing raw values, then crc32(mid): the first enveda-180 one, the first other-library one, '
                     'then the next; raw as the jobs uploaded them (fpnet and cssm float32), target_mass = median(prec) - 1.007276; '
                     'pred = model_<variant>.txt and pred_fold_mean = the mean of model_<variant>_f<k>.txt, on assemble(mid, smiles, raw, target_mass)',
                features={v: c for v, c in cols.items()}, molecules=out)


def resolve_sets(raw_inputs, raw_campaigns):
    """Validate and align repeatable --trainset/--fpnet/--ice/--gl/--cssm and --campaign arguments into per-set specs and
    parsed campaigns."""
    counts = {k: len(v) for k, v in raw_inputs.items() if v is not None}
    if not counts:
        set_specs = [dict(DEFAULTS)]
    elif max(counts.values()) == 1:
        set_specs = [{k: raw_inputs[k][0] if raw_inputs[k] else DEFAULTS[k] for k in MARKERS}]
    else:
        n = max(counts.values())
        bad = {k: len(raw_inputs[k] or []) for k in MARKERS if len(raw_inputs[k] or []) != n}
        if bad:
            raise Refused(f'multi-set inputs require all 5 flags ({", ".join("--" + k for k in MARKERS)}) {n} times each; mismatched: {bad}')
        set_specs = [{k: raw_inputs[k][i] for k in MARKERS} for i in range(n)]
    n_sets = len(set_specs)
    if not raw_campaigns:
        camp_strs = [None] * n_sets
        camp_expected = None
    else:
        if len(raw_campaigns) != n_sets:
            raise Refused(f'--campaign must be omitted or passed once per input set (expected {n_sets}, got {len(raw_campaigns)})')
        camp_strs = list(raw_campaigns)
        camp_expected = camp_strs[0] if n_sets == 1 else camp_strs
    campaigns = [parse_campaign(c) for c in camp_strs]
    return set_specs, campaigns, camp_strs, camp_expected


def check_disjoint(inps):
    """Refuse if any mid or key14 appears in more than one input set."""
    seen_mids, seen_keys = set(), set()
    for idx, inp in enumerate(inps):
        mids = {m['mid'] for m in inp['mols']}
        keys = {m['key14'] for m in inp['mols']}
        dup_mids = seen_mids & mids
        dup_keys = seen_keys & keys
        if dup_mids or dup_keys:
            raise Refused(
                f'set {idx + 1} overlaps earlier sets ({len(dup_mids)} shared mid(s) {sorted(dup_mids)[:5]}, '
                f'{len(dup_keys)} shared key14(s) {sorted(dup_keys)[:5]})'
            )
        seen_mids |= mids
        seen_keys |= keys


def input_entries(specs, dirs, inp, prefix=''):
    """Log each input in a set and build its _source.json metadata dictionary."""
    counted = dict(trainset=len(inp['trainset']), fpnet=len(inp['items']), ice=len(inp['sims']['ice']), gl=len(inp['sims']['gl']),
                   cssm=int(inp['cssm'].mid.nunique()))
    keep_res = ('pass', 'molecules', 'stopped_by', 'scored_share', 'finite_share', 'truth_forced', 'n_keep', 'items_sha256')
    entries = {}
    for k in MARKERS:
        e = dict(requested=specs[k], dir=dirs[k], molecules=counted[k])
        if k in JOBS:
            u, r = inp['uploads'][k], inp['results'][k]
            e.update(upload={**{f: u.get(f) for f in ('id', 'job', 'final', 'time_ist', 'campaign', 'rc', 'state')}, 'files': len(u.get('files') or [])},
                     result={f: r[f] for f in keep_res if f in r})
            log(f'{prefix}input {k}: {specs[k]}, campaign {u.get("campaign")}, uploaded {u.get("time_ist")} IST, final {u.get("final")}, '
                f'RESULT pass {r.get("pass")}, {r.get("molecules")} molecules ({counted[k]} counted)')
            if not u.get('final'):
                log(f'WARNING: {prefix}input {k} is a periodic upload, not the final one')
        else:
            summ = os.path.join(dirs[k], 'summary.json')
            s = load_json(summ) if os.path.exists(summ) else {}
            e.update(summary={f: s[f] for f in ('slug', 'slice_of', 'molecules', 'n_each', 'offset') if f in s})
            log(f'{prefix}input {k}: {specs[k]}, {counted[k]} molecules ({s.get("slug")}{", slice of " + s["slice_of"] if s.get("slice_of") else ""})')
        entries[k] = e
    return entries


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', default='/kaggle/input')
    for k in MARKERS:
        ap.add_argument('--' + k, action='append', default=None)
    ap.add_argument('--out', default='/kaggle/working'); ap.add_argument('--slug', default='casmi26-rejudge-model')
    ap.add_argument('--kernel', default=''); ap.add_argument('--dress', action='store_true')
    ap.add_argument('--campaign', action='append', default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    import lightgbm as lgb
    raw_inputs = {k: getattr(a, k) for k in MARKERS}
    log(f'lightgbm {lgb.__version__}, rdkit {rdkit.__version__}, numpy {np.__version__}, pandas {pd.__version__}, cores {os.cpu_count()}; '
        f'{"DRESS" if a.dress else "real"} run; campaign expected {a.campaign or "any"}; inputs {json.dumps(raw_inputs)}')
    try:
        set_specs, campaigns, camp_strs, camp_expected = resolve_sets(raw_inputs, a.campaign)
    except (Refused, ValueError) as e:
        log(f'REFUSED: {e}')
        return 1
    try:
        dirs_list, inps, dfs, infos = [], [], [], []
        for specs_i, camp_i in zip(set_specs, campaigns):
            dirs_i = locate(a.inputs, specs_i)
            inp_i = load(dirs_i, camp_i)
            df_i, info_i = table(inp_i)
            dirs_list.append(dirs_i)
            inps.append(inp_i)
            dfs.append(df_i)
            infos.append(info_i)
        check_disjoint(inps)
    except Refused as e:
        log(f'REFUSED: {e}')
        return 1
    if len(inps) == 1:
        inp, df, info = inps[0], dfs[0], infos[0]
        campaign_summary = inp['campaign']
        campaigns_summary = inp['campaigns']
        inputs_meta = input_entries(set_specs[0], dirs_list[0], inp)
        sets_meta = None
    else:
        non_empty = [d for d in dfs if len(d)]
        df = pd.concat(non_empty, ignore_index=True) if non_empty else dfs[0].copy()
        campaign_summary = ' + '.join(i['campaign'] for i in inps)
        campaigns_summary = {f'set{idx + 1}': i['campaigns'] for idx, i in enumerate(inps)}
        truth_ppm, target_of = {}, {}
        for info_i in infos:
            truth_ppm.update(info_i['truth_ppm'])
            target_of.update(info_i['target'])
        n_keeps = [info_i['n_keep'] for info_i in infos]
        info = dict(
            molecules=sum(i['molecules'] for i in infos),
            no_spectra=sum(i['no_spectra'] for i in infos),
            unscored=sum(i['unscored'] for i in infos),
            forced=sum(i['forced'] for i in infos),
            trainable=sum(i['trainable'] for i in infos),
            rank_mismatch=sum(i['rank_mismatch'] for i in infos),
            n_keep=n_keeps[0] if len(set(n_keeps)) == 1 else n_keeps,
            campaign=campaign_summary,
            rows=len(df),
            raw_finite={k: round(float(np.isfinite(df[k].to_numpy(np.float64)).mean()), 6) if len(df) else 0.0 for k in RAW},
            truth_ppm=truth_ppm,
            target=target_of,
        )
        inp = dict(mols=[m for i in inps for m in i['mols']], items=[x for i in inps for x in i['items']], campaign=campaign_summary)
        sets_meta = [
            dict(campaign=inp_i['campaign'], campaigns=inp_i['campaigns'], campaign_expected=camp_strs[idx],
                 inputs=input_entries(set_specs[idx], dirs_list[idx], inp_i, prefix=f'set {idx + 1} '))
            for idx, inp_i in enumerate(inps)
        ]
        inputs_meta = {f'set{idx + 1}': s['inputs'] for idx, s in enumerate(sets_meta)}
    src = dict(dress=a.dress, campaign=campaign_summary, campaigns=campaigns_summary, campaign_expected=camp_expected,
               model=f'your-username/{a.slug}', kernel=a.kernel, written_utc=time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()),
               code={n: sha256(os.path.join(HERE, n)) for n in ('train_ranker.py', 'rejudge_features.py')}, inputs=inputs_meta)
    if sets_meta is not None:
        src['sets'] = sets_meta
    log(f'table: {info["molecules"]} molecules of items.json, {info["trainable"]} trainable, {info["forced"]} forced (truth_rank > {info["n_keep"]} '
        f'or empty: not trained, truth row removed), {info["no_spectra"]} without spectra and {info["unscored"]} unscored (left out); '
        f'{info["rows"]} rows; raw finite {json.dumps(info["raw_finite"])}; truth_rank mismatches {info["rank_mismatch"]}')
    if info['rank_mismatch']:
        log(f'WARNING: {info["rank_mismatch"]} truth ranks by the channel score differ from rj-fpnet molecules.csv')
    if not info['trainable']:
        log('REFUSED: no trainable molecule')
        return 1

    lib = {m['mid']: m['lib'] for m in inp['mols']}
    ppm_mids = list(info['truth_ppm'])
    rule = mass_rule([lib[m] for m in ppm_mids], [info['truth_ppm'][m] for m in ppm_mids])
    for h in (ENVEDA, 'other'):
        r = rule[h]
        log(f'mass: truth |mass_ppm| {h}: {r["molecules"]} molecules, median {r["median_abs_ppm"]}, within 0.5 ppm {r["within_0.5ppm"]}')
    full = [c for c in FEATURES if not (rule['drop'] and c == 'mass_ppm')]
    cols = dict(full=full, nosim=[c for c in full if c not in SIM_FEATURES])
    log(f'mass: mass_ppm {"DROPPED (other-library truths within 0.5 ppm in most molecules)" if rule["drop"] else "kept"}; '
        f'columns full {len(cols["full"])}, nosim {len(cols["nosim"])}')

    summary = dict(dress=a.dress, campaign=inp['campaign'], table={k: v for k, v in info.items() if k not in ('truth_ppm', 'target')}, mass=rule,
                   proxy_top1=top1(df, df.proxy_leader.to_numpy(float)), params=PARAMS, step=STEP, targets=TARGETS, step6_rule=STEP6, variants={})
    log(f'proxy leader top-1 {summary["proxy_top1"]:.4f} over {df.mid.nunique()} molecules '
        f'({int(df[df.proxy_leader & df.truth].mid.nunique())} right proxy leaders)')
    oofs, tables, cut, boosters, folds = {}, [], {}, {}, {}
    os.makedirs(a.out, exist_ok=True)
    fold = df.fold_scaffold.to_numpy()
    for v, c in cols.items():
        t1 = time.time()
        folds[v] = {}
        oofs[v] = fit_oof(df, c, folds[v])
        t = cut_table(df, oofs[v], 'proxy_leader')
        cut[v] = dict(cuts(t), features=c, scale='oof', folds=sorted(folds[v]))
        diff = 0.0
        for k, b in folds[v].items():
            path = os.path.join(a.out, f'model_{v}_f{k}.txt')
            b.save_model(path)
            diff = max(diff, float(np.max(np.abs(lgb.Booster(model_file=path).predict(df.loc[fold == k, c].astype(np.float64)) - oofs[v][fold == k]))))
        log(f'variant {v}: fold boosters model_{v}_f<k>.txt for folds {sorted(folds[v])}; reloaded, they reproduce the OOF scores of their '
            f'held-out folds to {diff:.1e}')
        tables.append(t.assign(variant=v))
        tr = df.train.to_numpy(bool)
        s = dict(oof_top1=top1(df, oofs[v]), oof_top1_trainable=top1(df[tr], oofs[v][tr]), cuts={k: cut[v][k] for k in TARGETS},
                 at_cut={name: dict(coverage=cut[v]['coverage'][name], flip_right=cut[v]['flip_right'][name], precision=cut[v]['precision'][name],
                                    fires=cut[v]['fires'][name], by_half=by_half(df, oofs[v], cut[v][name]) if cut[v][name] is not None else None)
                         for name in TARGETS}, step6=step6(t), oof_seconds=round(time.time() - t1, 1))
        log(f'variant {v}: OOF top-1 {s["oof_top1"]:.4f} over all {df.mid.nunique()} molecules, {s["oof_top1_trainable"]:.4f} over the trainable '
            f'(proxy leader {summary["proxy_top1"]:.4f}); {len(c)} columns, {s["oof_seconds"]} s')
        for name in TARGETS:
            m = cut[v][name]
            if m is None:
                enough = t[t.fires >= MIN_FIRES]
                log(f'variant {v}: cut {name}: no margin with at least {MIN_FIRES} firings reaches {TARGETS[name]:.0%} precision (best there '
                    f'{np.nanmax(enough.precision.to_numpy(np.float64)) if len(enough) else float("nan"):.3f}; best with any firing '
                    f'{np.nanmax(t.precision.to_numpy(np.float64)) if t.fires.any() else float("nan"):.3f})')
                continue
            fr = cut[v]['flip_right'][name]
            log(f'variant {v}: cut {name}: margin {m:.2f}, fires {cut[v]["fires"][name]} = {cut[v]["coverage"][name]:.2%} of molecules, precision '
                f'{cut[v]["precision"][name]:.3f} (Wilson 95% lower bound {cut[v]["wilson95"][name]:.3f}), flips of right proxy leaders {int(t.loc[t.margin == m, "flips"].iloc[0])} of {int(t.right_leaders.iloc[0])}'
                f' = {"n/a" if fr is None else f"{fr:.2%}"}; by half {json.dumps(s["at_cut"][name]["by_half"])}')
            cov_ok, flip_ok = cut[v]['coverage'][name] >= STEP6['coverage'], fr is not None and fr <= STEP6['flip_right']
            log(f'step 6: variant {v} cut {name}: fires >= 3% {"yes" if cov_ok else "no"}, flips <= 1 in 20 right proxy leaders '
                f'{"yes" if flip_ok else "no"} -> {"both" if cov_ok and flip_ok else "one" if cov_ok or flip_ok else "neither"}')
        log(f'step 6: variant {v}: margins of the table meeting both: {json.dumps(s["step6"])}')
        summary['variants'][v] = s
        t1 = time.time()
        boosters[v] = _fit(df[df.train], c)
        boosters[v].save_model(os.path.join(a.out, f'model_{v}.txt'))
        log(f'variant {v}: model_{v}.txt on {int(df[df.train].mid.nunique())} molecules, {time.time() - t1:.0f} s')

    pd.concat(tables, ignore_index=True)[['variant', 'margin', 'fires', 'coverage', 'right', 'precision', 'wilson95', 'flips', 'flip_right',
                                          'molecules', 'right_leaders']].to_csv(os.path.join(a.out, 'oof_table.csv'), index=False, float_format='%.6g')
    df[['mid', 'smiles', 'lib', 'fold_scaffold', 'truth', 'proxy_leader', 'train']].assign(
        **{f'oof_{v}': o for v, o in oofs.items()}).to_csv(os.path.join(a.out, 'oof_scores.csv'), index=False, float_format='%.7g')
    dump_json(os.path.join(a.out, 'cuts.json'), cut, indent=1)
    dump_json(os.path.join(a.out, 'selftest.json'), selftest(inp, df, info, boosters, folds, cols))
    summary['seconds'] = round(time.time() - t0, 1)
    summary['versions'] = dict(lightgbm=lgb.__version__, rdkit=rdkit.__version__, numpy=np.__version__, pandas=pd.__version__, python=sys.version.split()[0])
    dump_json(os.path.join(a.out, 'summary.json'), summary, indent=1)
    dump_json(os.path.join(a.out, '_source.json'), src, indent=1)
    with open(os.path.join(a.out, 'README.md'), 'w') as f:
        f.write(f'# {a.slug}\n\n```\n{__doc__.strip()}\n```\n\nThis build: {"DRESS REHEARSAL (30-molecule inputs, cut table meaningless)" if a.dress else "real run"}, '
                f'campaign {inp["campaign"]}, {info["trainable"]} trainable molecules; inputs and code hashes in _source.json, numbers in summary.json.\n')
    dump_json(os.path.join(a.out, 'dataset-metadata.json'), dict(title=a.slug, id=f'your-username/{a.slug}', licenses=[dict(name='CC0-1.0')]))
    log(f'wrote {sorted(os.listdir(a.out))} in {summary["seconds"]} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
