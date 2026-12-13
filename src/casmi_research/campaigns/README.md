# GPU training campaigns

Write-up: [Section 8](../../../docs/08-compute-campaigns.md).

| Path | What it is |
|---|---|
| `controller.py` | the job controller: scheduling by cores and GPU memory, dependencies, deadlines, uploads, remote control, restart |
| `control_ds.py` | edits a session's remote queue in the private control dataset |
| `build_release.py` | packs controller, jobs and inputs into a session notebook and archive with a hash manifest |
| `build_dress.py`, `build_jobtest.py` | a rehearsal of a release, and a single job, on a hosted T4 |
| `module_copies.py` | refuses a job folder whose copy of a shared module differs from its source |
| `simulate.py`, `templates/` | sharded simulator jobs |
| `jobs/`, `slots/a`, `slots/b`, `slots/rj` | the job folders of the sessions: simulator fine-tuning, MIST adaptation, out-of-fold CSSM, GLACIER benchmark, re-judge features |
| `kaggle_cpu.py` | ships an analysis script to a hosted CPU notebook |
| `tests/` | controller, copy-check and control-dataset tests |

## How it was run

A session notebook and its archive were uploaded to an AIKosh A100 and run once; the controller then worked unattended and
uploaded results to private Kaggle datasets, read with the Kaggle CLI from a `kaggle.json` uploaded next to the notebook.
Dataset references use the placeholder `your-username`.

    python src/casmi_research/campaigns/tests/controller_unit_test.py
    python src/casmi_research/campaigns/tests/module_copies_test.py
    python src/casmi_research/campaigns/tests/control_ds_copies_test.py
    python src/casmi_research/campaigns/tests/run_tests.py          # Linux, about four minutes
