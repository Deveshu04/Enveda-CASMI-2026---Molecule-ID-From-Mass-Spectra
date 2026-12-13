"""Provenance: original.

Kaggle rehearsal of the ICEBERG spectra job: the benchmark tier on the kernel's GPUs, then the benchmark itself.

    python src/casmi_research/isomers/atlas/build_rehearsal.py <out_dir> [per_gpu] [batch] [minutes] [gpu|cpu] [max_shards]
"""
import json, os, sys

out = sys.argv[1]
per_gpu, batch, minutes = (int(x) for x in (sys.argv[2:5] + ['2', '48', '85'][len(sys.argv) - 2:]))
device = sys.argv[5] if len(sys.argv) > 5 else 'gpu'
max_shards = int(sys.argv[6]) if len(sys.argv) > 6 else 0
slug = 'casmi26-atlas-rehearsal' if device == 'gpu' else 'casmi26-atlas-cpucheck'

CELLS = ['''# ICEBERG spectra for candidate structures: rehearsal

Runs the benchmark tier of `your-username/casmi26-atlas-inputs` with the public simulator package
`ahmedberatozer/casmi26-iceberg` (ICEBERG 2.1, MassSpecGym checkpoint), then ranks every pool structure within 10 ppm
of each benchmark molecule by the similarity of its simulated spectrum to the measured timsTOF spectra.''',
         f'''import glob, json, os, subprocess, sys, time
import torch

PKG = os.path.dirname(sorted(glob.glob('/kaggle/input/**/ice_runner.py', recursive=True), key=len)[0])
INP = os.path.dirname(sorted(glob.glob('/kaggle/input/**/atlas_worker.py', recursive=True), key=len)[0])
OUT, SITE = '/kaggle/working/atlas', '/tmp/ice_site'
os.makedirs(OUT, exist_ok=True)
N_GPU = torch.cuda.device_count()
PER_GPU, BATCH, MINUTES, MAX_SHARDS = {per_gpu}, {batch}, {minutes}, {max_shards}
DEVICES = [f'cuda:{{i}}' for i in range(N_GPU) for _ in range(PER_GPU)] or ['cpu'] * PER_GPU
print(sys.version.split()[0], torch.__version__, [torch.cuda.get_device_name(i) for i in range(N_GPU)], os.cpu_count(), 'cpus')
print(PKG, INP, DEVICES)''',
         '''setup = ("import sys, types; sys.path.insert(0, sys.argv[1]); import ice_runner as R; "
         "print(R.setup_env(types.SimpleNamespace(pkg=sys.argv[1], site=sys.argv[2], any_rdkit=False), R.Log()))")
subprocess.run([sys.executable, '-c', setup, PKG, SITE], check=True)
stop = time.time() + MINUTES * 60
procs = []
for k, dev in enumerate(DEVICES):
    cmd = [sys.executable, f'{INP}/atlas_worker.py', '--pkg', PKG, '--structures', f'{INP}/structures.parquet', '--out', OUT,
           '--site', SITE, '--device', dev, '--worker', str(k), '--workers', str(len(DEVICES)), '--bs', str(BATCH),
           '--tier', '0', '--stop-at', str(stop), '--max-shards', str(MAX_SHARDS)]
    procs.append(subprocess.Popen(cmd, stdout=open(f'{OUT}/worker{k}.log', 'w'), stderr=subprocess.STDOUT))
while any(p.poll() is None for p in procs):
    time.sleep(120)
    print(time.strftime('%H:%M:%S'), len(glob.glob(f'{OUT}/shards/*.npz')), 'shards', flush=True)
print('exit codes', [p.returncode for p in procs])
for k in range(len(DEVICES)):
    print(f'--- worker {k}'); print(open(f'{OUT}/worker{k}.log').read()[-1200:])''',
         '''rows = [json.loads(l) for f in sorted(glob.glob(f'{OUT}/progress_w*.jsonl')) for l in open(f)]
if rows:
    wall = max(r['t'] for r in rows) - min(r['t'] - r['seconds'] for r in rows)
    total = sum(r['predictions'] for r in rows)
    print(f"{len(rows)} shards, {sum(r['structures'] for r in rows)} structures, {sum(r['with_spectra'] for r in rows)} with spectra, "
          f"{sum(r['rejected'] for r in rows)} rejected, {total} predictions, {sum(r['failed'] for r in rows)} failed")
    print(f'wall {wall / 60:.1f} min, {total / wall:.1f} predictions/s over {len(DEVICES)} workers')
    for k in range(len(DEVICES)):
        w = [r for r in rows if r['worker'] == k]
        if w:
            print(f"worker {k} on {w[0]['device']}: {sum(r['predictions'] for r in w) / sum(r['seconds'] for r in w):.1f}/s, "
                  f"model share {sum(r['model_seconds'] for r in w) / sum(r['seconds'] for r in w):.2f}, "
                  f"peak {max(r['gpu_mem_gb'] for r in w)} GB, batch {w[-1]['batch']}")''',
         '''r = subprocess.run([sys.executable, f'{INP}/atlas_bench.py', '--pkg', PKG, '--structures', f'{INP}/structures.parquet',
                    '--shards', f'{OUT}/shards', '--out', '/kaggle/working/bench_results.json',
                    f'{INP}/bench_np.json', f'{INP}/bench_enveda.json'], capture_output=True, text=True)
print(r.stdout[-3000:]); print(r.stderr[-3000:])''']

cells = [dict(cell_type='markdown', metadata={}, source=CELLS[0].splitlines(True))]
cells += [dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=c.splitlines(True)) for c in CELLS[1:]]
os.makedirs(out, exist_ok=True)
json.dump(dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')),
               nbformat=4, nbformat_minor=5), open(f'{out}/{slug}.ipynb', 'w'), indent=1)
image = json.load(open('ref/c6/kernel-metadata.json'))['docker_image']
json.dump({'id': f'your-username/{slug}', 'title': slug.replace('casmi26-', 'CASMI26 '), 'code_file': f'{slug}.ipynb', 'language': 'python',
           'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': device == 'gpu', 'enable_internet': False,
           'dataset_sources': ['ahmedberatozer/casmi26-iceberg', 'your-username/casmi26-atlas-inputs'], 'competition_sources': [],
           'kernel_sources': [], 'model_sources': [], 'docker_image': image}, open(f'{out}/kernel-metadata.json', 'w'), indent=2)
print(out, slug, 'per gpu', per_gpu, 'batch', batch, 'minutes', minutes, device, 'max shards', max_shards)
