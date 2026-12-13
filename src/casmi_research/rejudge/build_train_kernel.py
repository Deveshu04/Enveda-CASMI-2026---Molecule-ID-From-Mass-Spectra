"""Provenance: original.

Writes the Kaggle CPU kernel your-username/<kernel> that runs src/casmi_research/rejudge/train_ranker.py (with rejudge_features.py) on the
uploads of one or more A100 re-judge slots, into runs/kernels/nb_<kernel without casmi26->/.

    python src/casmi_research/rejudge/build_train_kernel.py --campaign <id | fpnet=<id>,ice=<id>,gl=<id>,cssm=<id>>
                                     [--s2-campaign <id | fpnet=...,...>] [--trainset O/S] [--fpnet O/S] [--ice ..] [--gl ..] [--cssm ..]
                                     [--slug casmi26-rejudge-model] [--dress]
    kaggle kernels push -p runs/kernels/nb_rejudge_train

Inputs default to your-username/casmi26-rejudge-{trainset,fpnet,ice,gl,cssm} (plus the `-s2` equivalents when --s2-campaign is
given, or repeat all 5 input flags and --campaign for arbitrary multi-set builds). Kaggle mounts the latest version of each: a
/<version> suffix in dataset_sources is accepted by the CLI and dropped by the server (kernel version 1, Nov 25: fpnet/1 pushed,
the server kept your-username/casmi26-rejudge-fpnet and mounted version 2), so it is refused here. --campaign ties the uploads to
A100 campaigns instead (train_ranker.parse_campaign): one id for all four, or one per upload when a job was resumed in slot 2 and
uploaded under the slot-2 campaign; the kernel refuses an upload whose _upload.json names another campaign than the one named
for it. Each upload's campaign is `campaign` in its _upload.json (slot 1: also in final.json of casmi26-a100-campaign-a).
The Nov 25 dry run on the 30-molecule rehearsal (ruling R22):
    --trainset your-username/casmi26-rejudge-trainset-dress --campaign ec7137dd1f25 --dress
The kernel writes the model dataset's files and its dataset-metadata.json (id your-username/<slug>) to /kaggle/working;
publish them from the downloaded output (`kaggle datasets create`, later `kaggle datasets version`, run from the parent folder).
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, HERE)
from train_ranker import parse_campaign
NAMES = ('trainset', 'fpnet', 'ice', 'gl', 'cssm')
S1_DEFAULTS = {k: 'your-username/casmi26-rejudge-' + k for k in NAMES}
S2_DEFAULTS = {k: 'your-username/casmi26-rejudge-' + k + '-s2' for k in NAMES}
CODE = ('rejudge_features.py', 'train_ranker.py')
WHEEL = 'metric/rdkit-2026-3-3-wheel'
SCRIPT = '''"""Kaggle CPU kernel {kernel}, written by src/casmi_research/rejudge/build_train_kernel.py: src/casmi_research/rejudge/train_ranker.py on {inputs}."""
import os, runpy, sys
CODE = {code!r}
D = '/tmp/rejudge'
os.makedirs(D, exist_ok=True)
for name, text in CODE.items():
    with open(os.path.join(D, name), 'w', encoding='utf8', newline='') as f:
        f.write(text)
sys.argv = {argv!r}
runpy.run_path(os.path.join(D, 'train_ranker.py'), run_name='__main__')
'''


def resolve_kernel_sets(a, ap):
    """Validate and expand single-set, --s2-campaign, or repeatable multi-set CLI args into (set_specs, camp_strs, camps_list)."""
    raw_inputs = {k: getattr(a, k) for k in NAMES}
    counts = {k: len(v) for k, v in raw_inputs.items() if v is not None}
    if not counts:
        set_specs = [dict(S1_DEFAULTS)]
    elif max(counts.values()) == 1:
        set_specs = [{k: raw_inputs[k][0] if raw_inputs[k] else S1_DEFAULTS[k] for k in NAMES}]
    else:
        n = max(counts.values())
        bad = {k: len(raw_inputs[k] or []) for k in NAMES if len(raw_inputs[k] or []) != n}
        if bad:
            ap.error(f'multi-set inputs require all 5 flags ({", ".join("--" + k for k in NAMES)}) {n} times each; mismatched: {bad}')
        set_specs = [{k: raw_inputs[k][i] for k in NAMES} for i in range(n)]
    if a.s2_campaign is not None:
        if len(set_specs) > 1:
            ap.error('--s2-campaign cannot be combined with repeated set flags')
        if len(a.campaign) != 1:
            ap.error('--campaign must be passed once when using --s2-campaign')
        set_specs.append(dict(S2_DEFAULTS))
        camp_strs = [a.campaign[0], a.s2_campaign]
    else:
        if len(a.campaign) != len(set_specs):
            ap.error(f'--campaign must be passed once per input set (expected {len(set_specs)}, got {len(a.campaign)})')
        camp_strs = list(a.campaign)
    for specs_i in set_specs:
        for k, s in specs_i.items():
            p = s.split('/')
            if len(p) != 2 or not all(p):
                ap.error(f'--{k} {s}: expected owner/slug (Kaggle mounts the latest version; --campaign selects the slot)')
    camps_list = []
    for c_str in camp_strs:
        try:
            camps_list.append(parse_campaign(c_str))
        except ValueError as e:
            ap.error(str(e))
    return set_specs, camp_strs, camps_list


def main(argv=None, kernels_dir=None):
    ap = argparse.ArgumentParser()
    for k in NAMES:
        ap.add_argument('--' + k, action='append', default=None)
    ap.add_argument('--campaign', action='append', required=True)
    ap.add_argument('--s2-campaign', default=None)
    ap.add_argument('--slug', default='casmi26-rejudge-model')
    ap.add_argument('--kernel', default='casmi26-rejudge-train')
    ap.add_argument('--dress', action='store_true')
    a = ap.parse_args(argv)

    set_specs, camp_strs, camps_list = resolve_kernel_sets(a, ap)
    all_dataset_slugs = list(dict.fromkeys(s for specs_i in set_specs for s in specs_i.values()))
    code = {n: open(os.path.join(HERE, n), 'rb').read().decode('utf8') for n in CODE}
    kid = f'your-username/{a.kernel}'
    train_argv = ['train_ranker.py', '--inputs', '/kaggle/input', '--out', '/kaggle/working', '--slug', a.slug, '--kernel', kid]
    for specs_i, camp_str in zip(set_specs, camp_strs):
        train_argv += ['--campaign', camp_str]
        train_argv += [x for k in NAMES for x in ('--' + k, specs_i[k])]
    if a.dress:
        train_argv.append('--dress')
    d = os.path.join(kernels_dir or os.path.join(ROOT, 'runs', 'kernels'), 'nb_' + a.kernel.removeprefix('casmi26-').replace('-', '_'))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, a.kernel + '.py'), 'w', encoding='utf8', newline='') as f:
        f.write(SCRIPT.format(kernel=kid, inputs=', '.join(all_dataset_slugs), code=code, argv=train_argv))
    with open(os.path.join(d, 'kernel-metadata.json'), 'w') as f:
        json.dump({'id': kid, 'title': a.kernel, 'code_file': a.kernel + '.py', 'language': 'python', 'kernel_type': 'script', 'is_private': True,
                   'enable_gpu': False, 'enable_internet': False, 'dataset_sources': list(dict.fromkeys(all_dataset_slugs + [WHEEL])),
                   'competition_sources': [], 'kernel_sources': [], 'model_sources': []}, f, indent=2)
    rel = d if os.path.splitdrive(d)[0].lower() != os.path.splitdrive(ROOT)[0].lower() else os.path.relpath(d, ROOT)
    print(rel, kid, '->', f'your-username/{a.slug}', '(DRESS)' if a.dress else '(real)',
          'campaigns', json.dumps(camps_list[0] if len(camps_list) == 1 else camps_list))
    print('inputs', json.dumps(set_specs[0] if len(set_specs) == 1 else set_specs))
    print('code sha256', {n: hashlib.sha256(t.encode('utf8')).hexdigest()[:16] for n, t in code.items()})


if __name__ == '__main__':
    main()
