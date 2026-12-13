# 8. GPU training campaigns

Code: [`src/casmi_research/campaigns/`](../src/casmi_research/campaigns/README.md).

## Setting

Besides hosted notebook GPUs, the work used booked sessions on a single A100 (AIKosh) of about 22 hours each. A session
starts from one uploaded notebook and one archive; nobody is at the machine while it runs, and anything not uploaded before
the session ends is lost. The campaign code turns such a session into an unattended, restartable batch system.

## Controller

`controller.py` runs a queue of jobs, each a folder with a `job.json` (command, CPU cores, GPU memory, inputs, outputs,
dependencies, priority, deadline):

- **Scheduling.** Jobs start when their dependencies have finished and their cores and GPU memory are free; a job marked
  `gpu_optional` gives up GPU memory to a waiting GPU job; per-job deadlines and a global stop end jobs in time for uploads.
- **Inputs and outputs.** Inputs are downloaded or linked and hashed before a job starts, with a timeout and retries;
  outputs are uploaded to private datasets periodically and at the end, with retries after failures.
- **Remote control.** During a session, new jobs and cancellations arrive through a private control dataset that the
  controller polls, so work can be redirected without access to the machine.
- **Restart.** The controller can be restarted at any time and resumes from its state files; finished shards of sharded
  jobs are never recomputed.

`build_release.py` packs the controller, the job folders and their inputs into a release (notebook plus archive) with a
manifest of hashes; with the same inputs a rebuild reproduces the manifest exactly. The release inputs (simulator packages,
pool tables, benchmark inputs) come from the challenge data and are not distributed, so releases cannot be rebuilt from this
repository alone. `build_dress.py` turns a release into a short rehearsal on a
hosted T4, and `build_jobtest.py` runs one job there, so every job ran once before a session started. A job folder may hold
a copy of a shared module; `module_copies.py` refuses to build when a copy differs from its source.

## Sessions and their jobs

| Session | Jobs | Section |
|---|---|---|
| 30 October | contrastive model and forward-model trainers | 3 |
| 11 to 12 November | ICEBERG atlas of the candidate pool; ICEBERG and GLACIER fine-tuning | 4 |
| 19 November, two sessions | MIST natural-product adaptation; GLACIER PubChem-isomer benchmark, five out-of-fold CSSMs and their evaluation | 3, 4 |
| 27 and 28 November | re-judge training sets: fold-safe FPNet, ICEBERG, GLACIER and CSSM scores (`slots/rj/`) | 5 |

The session folders keep their session letters: `slots/a` (MIST natural-product adaptation), `slots/b` (out-of-fold CSSMs and
the GLACIER benchmark) and `slots/rj` (re-judge features); `build_release.py --slot a|b` selects one.

## Tests

`campaigns/tests/run_tests.py` runs three campaigns at once for about four minutes with fake jobs and a stand-in for the platform's
command-line tool: dependency chains, failing jobs, core and GPU-memory limits, deadlines, global stop, invalid jobs,
controller restart, the remote queue, uploads with failures and refusals, elastic yield and the final ship step.
`controller_unit_test.py`, `module_copies_test.py` and `control_ds_copies_test.py` in the same folder test the scheduler, the
copy check and the control dataset; `two_slot_test.py` runs two sessions side by side. All run in CI on Linux.
