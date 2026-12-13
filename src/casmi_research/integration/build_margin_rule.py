"""Provenance: original.

Builds the margin-rule variant of the reference configuration: arm b's cap of 15 lists replaced by a minimum fused margin.

    python src/casmi_research/integration/build_margin_rule.py <kernel folder of the reference configuration> [margin]

The kernel folder is relative to the repository root (runs/kernels/<slug>, see integration/README.md); the output goes to
runs/kernels/casmi26-margin-rule/.
The margin (default 1.25) comes from casmi26-bench-r1 (src/casmi_research/benchmark/swap_threshold.py).
"""
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from casmi_research.config import dataset  # noqa: E402
SRC = ROOT / sys.argv[1] if len(sys.argv) > 1 else None
MARGIN = float(sys.argv[2]) if len(sys.argv) > 2 else 1.25
SLUG = 'casmi26-margin-rule'
OLD = "# ours: the neural rank-1 swap above, run again after the ranks 2-25 fusion as arm b (lists ICE or GL scored, cap 15)\nC2_ARM, C2_CAP = 'b', 15\n"
NEW = f'''# ours: the neural rank-1 swap above, run again after the ranks 2-25 fusion as arm b (lists ICE or GL scored), every list
# whose fused margin reaches C2B_MIN_MARGIN
C2_ARM, C2_CAP, C2B_MIN_MARGIN = 'b', 400, {MARGIN}
_c2_neural_every = _c2_neural


def _c2_neural(arm, final, *rest):
    found, st = _c2_neural_every(arm, final, *rest)
    if arm == 'b':
        found = [e for e in found if e['metric'] >= C2B_MIN_MARGIN and len(set(final[e['mid']])) == len(final[e['mid']])]
    return found, st


'''


def main():
    assert SRC is not None, 'usage: build_margin_rule.py <kernel folder> [margin]'
    nb = json.loads(next(SRC.glob('*.ipynb')).read_text(encoding='utf-8'))
    hit = [c for c in nb['cells'] if c['cell_type'] == 'code' and ''.join(c['source']).startswith(OLD)]
    assert len(hit) == 1, len(hit)
    code = ''.join(hit[0]['source']).replace(OLD, NEW)
    ast.parse(code)
    hit[0]['source'] = code
    note = [c for c in nb['cells'] if c['cell_type'] == 'markdown' and 'the agreed challenger with the largest fused margin takes rank 1 (cap 15).' in ''.join(c['source'])]
    assert len(note) == 1, len(note)
    note[0]['source'] = ''.join(note[0]['source']).replace(
        "unchanged except `C2_ARM = 'b'`", "as `C2_ARM = 'b'`").replace(
        'the agreed challenger with the largest fused margin takes rank 1 (cap 15).',
        f'the agreed challenger takes rank 1 when its fused margin over the leader is at least {MARGIN}. On 208 Enveda molecules that the '
        'stage-1 checkpoints of the four scorers never saw, this margin put the answer first in a third of the lists led by a wrong isomer '
        'and replaced no right leader.')
    out = ROOT / 'runs' / 'kernels' / SLUG
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{SLUG}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    meta = json.loads((SRC / 'kernel-metadata.json').read_text())
    meta.update(id=dataset(SLUG), title=SLUG, code_file=f'{SLUG}.ipynb')
    meta.pop('id_no', None)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(out, (out / f'{SLUG}.ipynb').stat().st_size, 'bytes, margin', MARGIN)


if __name__ == '__main__':
    main()
