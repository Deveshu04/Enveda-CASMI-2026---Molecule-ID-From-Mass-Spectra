# Provenance: original.
# %% [markdown]
# # CASMI 2026 — contrastive model 4: cssm3 continued on mass-targeted PubChem decoys
#
# Runs the standalone trainer (`casmi26-trainers`, also used off Kaggle) on the training bundle: every structure is
# paired with the hardest 2 of 16 PubChem structures within 10 ppm, and validation ranks the truth among up to 200
# PubChem structures within 5 ppm. cssm3 is evaluated first as the reference.
# %%
import glob, subprocess, sys
BUNDLE = sorted(glob.glob('/kaggle/input/**/struct_fp.npy', recursive=True), key=len)[0].rsplit('/', 1)[0]
CODE = sorted(glob.glob('/kaggle/input/**/train_cssm.py', recursive=True), key=len)[0].rsplit('/', 1)[0]
p = subprocess.Popen([sys.executable, '-u', f'{CODE}/train_cssm.py', '--data', BUNDLE, '--out', '/kaggle/working', '--name', 'cssm4',
                      '--budget', '11', '--init', f'{BUNDLE}/cssm3.pt', '--compare', f'{BUNDLE}/cssm3.pt'],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout: print(line, end='', flush=True)
assert p.wait() == 0
