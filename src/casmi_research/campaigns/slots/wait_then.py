"""Provenance: original.

Start a job's command at a given IST time: python wait_then.py HH:MM -- <command ...>.

A time more than 2 hours in the past means the next day; the wait ends an hour before JOB_DEADLINE at the latest.
The command replaces this process, so the controller's SIGTERM reaches it directly."""
import datetime as dt
import os
import sys
import time

at, cmd = sys.argv[1], sys.argv[sys.argv.index('--') + 1:]
ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
now = dt.datetime.now(ist)
h, m = map(int, at.split(':'))
t = now.replace(hour=h, minute=m, second=0, microsecond=0)
if t < now - dt.timedelta(hours=2):
    t += dt.timedelta(days=1)
start = min(t.timestamp(), float(os.environ.get('JOB_DEADLINE', 'inf')) - 3600)
print(f'{now:%H:%M} IST: start at {dt.datetime.fromtimestamp(start, ist):%H:%M} IST: {" ".join(cmd)}', flush=True)
while time.time() < start:
    time.sleep(min(60.0, max(1.0, start - time.time())))
os.execvp(cmd[0], cmd)
