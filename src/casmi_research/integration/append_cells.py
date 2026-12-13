"""Provenance: original.

Build a kernel folder from a base notebook folder plus the cells of `# %%` source files.

    python src/casmi_research/integration/append_cells.py <slug> "<title>" <cells.py> [<cells.py> ...] --base <kernel folder>
                                                         [--set NAME=VALUE ...] [--after <text>]

--base is a kernel folder relative to the repository root: a community notebook pulled with `kaggle kernels pull -m` into
ref/<name>, or an earlier output in runs/kernels/. --after inserts the cells after the first cell containing <text> instead
of at the end. --set replaces the first top-level line `NAME = ...` of the appended cells (value written as given). Every
code cell is parsed with ast before writing; kernel-metadata.json is copied from the base with the new id, title and file.
The output goes to runs/kernels/<slug>/.
"""
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from casmi_research.config import dataset  # noqa: E402


def cells_of(path):
    out, kind, buf = [], None, []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.startswith('# %%'):
            if kind is not None:
                out.append((kind, buf))
            kind, buf = ('markdown' if '[markdown]' in line else 'code'), []
            continue
        if kind == 'markdown':
            line = line[2:] if line.startswith('# ') else line.lstrip('#')
        buf.append(line)
    if kind is not None:
        out.append((kind, buf))
    return [(k, '\n'.join(b).strip('\n')) for k, b in out]


def main(argv):
    sets = {}
    args = []
    base, after = None, None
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
    slug, title, files = args[0], args[1], args[2:]
    assert base is not None, '--base <kernel folder> is required'
    nb_file = next(base.glob('*.ipynb'))
    nb = json.loads(nb_file.read_text(encoding='utf-8'))
    new = [c for f in files for c in cells_of(f)]
    done = set()
    for i, (kind, src) in enumerate(new):
        if kind != 'code':
            continue
        for name, value in sets.items():
            if name in done:
                continue
            pat = re.compile(rf'^{re.escape(name)} = .*$', re.M)
            if pat.search(src):
                src = pat.sub(f'{name} = {value}', src, count=1)
                done.add(name)
        new[i] = (kind, src)
    missing = set(sets) - done
    assert not missing, f'--set names not found: {missing}'
    at = len(nb['cells']) if after is None else 1 + next(i for i, c in enumerate(nb['cells']) if after in ''.join(c['source']))
    for kind, src in new:
        lines = src.split('\n')
        cell = {'cell_type': kind, 'metadata': {}, 'source': [l + '\n' for l in lines[:-1]] + [lines[-1]]}
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        nb['cells'].insert(at, cell)
        at += 1
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            src = ''.join(c['source'])
            ast.parse('\n'.join(l for l in src.split('\n') if not l.lstrip().startswith(('!', '%'))))
    out = ROOT / 'runs' / 'kernels' / slug
    out.mkdir(parents=True, exist_ok=True)
    code_file = slug + '.ipynb'
    (out / code_file).write_text(json.dumps(nb, ensure_ascii=False), encoding='utf-8')
    meta = json.loads((base / 'kernel-metadata.json').read_text(encoding='utf-8'))
    meta.pop('id_no', None)
    meta.update(id=dataset(slug), title=title, code_file=code_file)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(out, len(nb['cells']), 'cells;', 'set', sets or '-')


if __name__ == '__main__':
    main(sys.argv[1:])
