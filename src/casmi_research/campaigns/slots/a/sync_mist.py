"""Provenance: original.

Copies the shared MIST natural-product code into the slot-A job folders:
python src/casmi_research/campaigns/slots/a/sync_mist.py (from the repository root).
Canonical: src/casmi_research/encoders/mist/mist_aug.py and jobs/mist-prep/{mistnp,train,eval}.py. Each job folder carries
what its cmd runs."""
import os, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
J = os.path.join(HERE, 'jobs')
SRC = os.path.join(HERE, '..', '..', '..', 'encoders', 'mist', 'mist_aug.py')
plan = {'mist-prep': ['mist_aug.py'], 'mist-np-clean': ['mist_aug.py', 'mistnp.py', 'train.py'],
        'mist-np-tims': ['mist_aug.py', 'mistnp.py', 'train.py'], 'mist-eval': ['mist_aug.py', 'mistnp.py', 'eval.py']}
for job, files in plan.items():
    for f in files:
        src = SRC if f == 'mist_aug.py' else os.path.join(J, 'mist-prep', f)
        shutil.copyfile(src, os.path.join(J, job, f))
        print(job, f)
