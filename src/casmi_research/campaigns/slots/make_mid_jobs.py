"""Provenance: original.

Nov 19 mid-slot jobs: interim evaluations on idle cores, queued through control_ds.py.

slot A mist-eval-1600, mist-eval-2200: mist-eval's evaluation of the current best checkpoints of mist-np-clean and
mist-np-tims at 16:00 and 22:00 IST (no needs: the trainers save their best checkpoint atomically from step 0).
slot B oof-eval-f0: oof-eval on fold 0 alone, once cssm-oof-f0 and gl-pcisomer have finished.
None of them is a ship's `needs`; each uploads to its own dataset."""
import json
import shutil
from pathlib import Path

S = Path(__file__).resolve().parent


def make(slot, src, name, edit):
    d = S / slot / 'queue-mid' / name
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(S / slot / 'jobs' / src, d)
    j = json.loads((d / 'job.json').read_text())
    j['name'] = name
    edit(j, d)
    (d / 'job.json').write_text(json.dumps(j, indent=1) + '\n')
    print(d, json.dumps(j)[:400])


MIX = 'mix={ROOT}/runs/mist-np-mix/mist_np_mix.ckpt'


def mist_mid(at, stop_by, extra=()):
    def edit(j, d):
        shutil.copy(S / 'wait_then.py', d / 'wait_then.py')
        j['cmd'] = ['python', 'wait_then.py', at, '--'] + j['cmd'] + [x for a in extra for x in ('--adapted', a)]
        j['needs'] = []
        j['upload'] = 'your-username/casmi26-mist-np-eval-' + at.replace(':', '')
        j['priority'] = 50
        j['stop_by'] = stop_by
    return edit


def mist_mix(j, d):
    """The clean recipe with half pool, half replay rows: the clean job's replay Tanimoto fell 0.024 (guard 0.02) by step
    13,766, so it keeps no checkpoint past step 0; peak GPU 2.6 GiB, so 3.5 GiB fits beside the two trainers."""
    i = j['cmd'].index('--minutes')
    j['cmd'][i + 1] = '900'
    j['cmd'] += ['--np-batch', '128', '--replay-batch', '128', '--name', 'mist_np_mix']
    j['gpu_mem_gib'] = 3.5
    j['upload'] = 'your-username/casmi26-mist-np-mix'


def mist_eval_mix(j, d):
    c = j['cmd']
    i = c.index('--adapted')
    j['cmd'] = c[:i] + ['--adapted', MIX] + c[i + 4:]
    j['needs'] = ['mist-np-mix']
    j['upload'] = 'your-username/casmi26-mist-np-eval-mix'


def oof_f0(j, d):
    j['cmd'] = j['cmd'] + ['--jobs', 'cssm-oof-f0']
    j['needs'] = ['cssm-oof-f0', 'gl-pcisomer']
    j['upload'] = 'your-username/casmi26-cssm-oof-eval-f0'
    j['priority'] = 40


make('a', 'mist-eval', 'mist-eval-1600', mist_mid('16:00', '21:30'))
make('a', 'mist-eval', 'mist-eval-2200', mist_mid('22:00', '04:30'))
make('b', 'oof-eval', 'oof-eval-f0', oof_f0)
# 11:30: replace the two interim evaluations (cancelled) by ones that also read mist-np-mix
make('a', 'mist-np-clean', 'mist-np-mix', mist_mix)
make('a', 'mist-eval', 'mist-eval-mix', mist_eval_mix)
make('a', 'mist-eval', 'mist-eval-1630', mist_mid('16:30', '21:30', [MIX]))
make('a', 'mist-eval', 'mist-eval-2230', mist_mid('22:30', '04:30', [MIX]))


# 15:55: the replay guard (0.02) holds every clean and mix checkpoint at step 0 (replay Tanimoto 0.4406 -> 0.417 / 0.410
# from step 13,766 on and flat, while np inner-val MRR 0.535 -> 0.62 by 120 min); mix is cancelled for the clean recipe
# with guard 0.05 over 240 min, and mist-eval-2230 / mist-eval-mix for its evaluation (with tims) once it ends.
def clean_g5(j, d):
    i = j['cmd'].index('--minutes')
    j['cmd'][i + 1] = '240'
    j['cmd'] += ['--guard', '0.05', '--name', 'mist_np_clean_g5']
    j['gpu_mem_gib'] = 3.5
    j['upload'] = 'your-username/casmi26-mist-np-clean-g5'


def eval_g5(j, d):
    c = j['cmd']
    i = c.index('--adapted')
    j['cmd'] = c[:i] + ['--adapted', 'clean5={ROOT}/runs/mist-np-clean-g5/mist_np_clean_g5.ckpt',
                        '--adapted', 'tims={ROOT}/runs/mist-np-tims/mist_np_tims.ckpt'] + c[i + 4:]
    j['needs'] = ['mist-np-clean-g5']
    j['upload'] = 'your-username/casmi26-mist-np-eval-g5'


make('a', 'mist-np-clean', 'mist-np-clean-g5', clean_g5)
make('a', 'mist-eval', 'mist-eval-g5', eval_g5)
