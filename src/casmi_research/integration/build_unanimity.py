"""Provenance: original.

Build a kernel from a notebook that holds the twelve-scorer ranks 2-25 fusion cell of community pipeline C17 (cosmorin):
one export line added to that fusion cell, then the cells of `# %%` source files (default
src/casmi_research/integration/cells/unanimity_swap.py) right after it.

    python src/casmi_research/integration/build_unanimity.py <slug> "<title>" [<cells.py> ...] --base <kernel folder>
                                                            [--set NAME=VALUE ...] [--after <text>]

--base is a kernel folder relative to the repository root (ref/<name> or runs/kernels/<slug>); --after inserts the cells
after the first cell containing <text> instead of right after the fusion cell. The output goes to runs/kernels/<slug>/. --set replaces the first top-level line `NAME = ...` of the inserted cells. Every code cell is parsed with ast; the notebook
is written without indentation (Kaggle rejects pushes above about 1.05 MB); kernel-metadata.json is written fresh.
"""
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from casmi_research.config import dataset  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
from append_cells import cells_of  # noqa: E402

ANCHOR = '        ix = np.arange(K, dtype=np.float64)\n'
EXPORT = '        _NEON17_EXPORT[mid] = (list(top25), np.stack(cols_self, axis=1), list(model_names), valid.copy())\n'


def to_cell(kind, src):
    lines = src.split('\n')
    cell = {'cell_type': kind, 'metadata': {}, 'source': [l + '\n' for l in lines[:-1]] + [lines[-1]]}
    if kind == 'code':
        cell.update(execution_count=None, outputs=[])
    return cell


def main(argv):
    sets, args, base, after = {}, [], None, None
    it = iter(argv)
    for a in it:
        if a == '--set':
            name, value = next(it).split('=', 1)
            sets[name] = value
        elif a == '--base':
            base = ROOT / next(it)
        elif a == '--after':
            after = next(it)
        else:
            args.append(a)
    slug, title, files = args[0], args[1], args[2:] or [str(Path(__file__).parent / 'cells' / 'unanimity_swap.py')]
    assert base is not None, '--base <kernel folder> is required'
    nb = json.loads(next(base.glob('*.ipynb')).read_text(encoding='utf-8'))
    idx = [i for i, c in enumerate(nb['cells']) if 'def run_neon17_e160_12arch_fdb_fusion' in ''.join(c['source'])]
    assert len(idx) == 1, idx
    k = idx[0]
    src = ''.join(nb['cells'][k]['source'])
    assert src.count(ANCHOR) == 1 and '_NEON17_EXPORT' not in src
    src = '_NEON17_EXPORT = {}\n' + src.replace(ANCHOR, EXPORT + ANCHOR)
    nb['cells'][k] = dict(nb['cells'][k], source=to_cell('code', src)['source'])
    new = [c for f in files for c in cells_of(f)]
    done = set()
    for i, (kind, s) in enumerate(new):
        if kind != 'code':
            continue
        for name, value in sets.items():
            pat = re.compile(rf'^{re.escape(name)} = .*$', re.M)
            if name not in done and pat.search(s):
                s = pat.sub(f'{name} = {value}', s, count=1)
                done.add(name)
        new[i] = (kind, s)
    assert not set(sets) - done, f'--set names not found: {set(sets) - done}'
    at = k if after is None else next(i for i, c in enumerate(nb['cells']) if after in ''.join(c['source']))
    nb['cells'][at + 1:at + 1] = [to_cell(kind, s) for kind, s in new]
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            s = ''.join(c['source'])
            ast.parse('\n'.join(l for l in s.split('\n') if not l.lstrip().startswith(('!', '%'))))
    out = ROOT / 'runs' / 'kernels' / slug
    out.mkdir(parents=True, exist_ok=True)
    code_file = slug + '.ipynb'
    text = json.dumps(nb, ensure_ascii=False)
    (out / code_file).write_text(text, encoding='utf-8')
    meta = json.loads((base / 'kernel-metadata.json').read_text(encoding='utf-8'))
    meta.pop('id_no', None)
    meta.update(id=dataset(slug), title=title, code_file=code_file)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(out, len(nb['cells']), 'cells;', len(text.encode('utf-8')), 'bytes; set', sets or '-')


if __name__ == '__main__':
    main(sys.argv[1:])
