"""Append PBS jobs to results/compute_log.csv, the project's record of compute time and hardware
(for the report). Data come from the PBS server logs via tracejob, because PBS here keeps no job
history. Append-only: a job already in the ledger is never rewritten. Server logs are rotated,
so add each job soon after it finishes.

Usage (login node, light): env/bin/python code/compute_ledger.py JOBID[:purpose[:ngpus]] ...
The PBS server logs do not record GPU requests, so ngpus must be given for jobs in the gpu queue
(take it from the job script's select line, or the Resource_List printed by code/pbs_common.sh).
GPU index used and peak GPU memory are not in the PBS logs; training scripts print them in their
own logs, and the ledger's log column points there.
"""
import csv
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

BASE = Path("/home/jamimamul.10894/coal_gangue_detection_classification")
LEDGER = BASE / "results/compute_log.csv"
FIELDS = ["job_id", "job_name", "queue", "purpose", "node", "ncpus_req", "mem_req_gb", "ngpus_req",
          "queued", "started", "ended", "walltime", "walltime_s", "cput", "cpupercent", "mem_used_gb",
          "exit_status", "gpu_hours", "cpu_core_hours_alloc", "added", "source"]
TS = r"(\d\d/\d\d/\d{4} \d\d:\d\d:\d\d)"


def hms_to_s(t):
    h, m, s = (int(x) for x in t.split(":"))
    return h * 3600 + m * 60 + s


def parse(jobid, ngpus_arg):
    out = subprocess.run(["tracejob", "-n", "120", jobid], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, universal_newlines=True).stdout
    q = re.search(TS + r"\s+S\s+Job Queued .*?job name = (\S+), queue = (\S+)", out)
    r = re.search(TS + r"\s+S\s+Job Run .*?exec_vnode \(([^)]*)\)", out)
    e = re.search(TS + r"\s+S\s+Exit_status=(-?\d+) (.*)", out)
    if not (q and r and e):
        sys.exit("job %s: queued/run/exit lines not all found in server logs (still running, or logs rotated)" % jobid)
    vnode = r.group(2)
    used = dict(kv.split("=", 1) for kv in e.group(3).split() if "=" in kv)
    mem_req = re.search(r"mem=(\d+)kb", vnode)
    ncpus = int(re.search(r"ncpus=(\d+)", vnode).group(1))
    wall = used.get("resources_used.walltime", "00:00:00")
    ws = hms_to_s(wall)
    if ngpus_arg == "":
        if q.group(3) == "gpu":
            sys.exit("job %s is in the gpu queue: give ngpus explicitly (JOBID:purpose:ngpus)" % jobid)
        ng = 0
    else:
        ng = int(ngpus_arg)
    iso = lambda t: datetime.strptime(t, "%m/%d/%Y %H:%M:%S").strftime("%Y-%m-%d %H:%M:%S")
    return {
        "job_id": jobid, "job_name": q.group(2), "queue": q.group(3),
        "node": vnode.split(":")[0],
        "ncpus_req": ncpus,
        "mem_req_gb": round(int(mem_req.group(1)) / 1048576, 1) if mem_req else "",
        "ngpus_req": ng,
        "queued": iso(q.group(1)), "started": iso(r.group(1)), "ended": iso(e.group(1)),
        "walltime": wall, "walltime_s": ws,
        "cput": used.get("resources_used.cput", ""),
        "cpupercent": used.get("resources_used.cpupercent", ""),
        "mem_used_gb": round(int(used.get("resources_used.mem", "0kb")[:-2]) / 1048576, 2),
        "exit_status": e.group(2),
        "gpu_hours": round(ng * ws / 3600, 3),
        "cpu_core_hours_alloc": round(ncpus * ws / 3600, 3),
        "added": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": "tracejob",
    }


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    have = set()
    if LEDGER.exists():
        with open(str(LEDGER)) as fh:
            have = {row["job_id"] for row in csv.DictReader(fh)}
    new = []
    for arg in sys.argv[1:]:
        jobid, _, rest = arg.partition(":")
        head, _, tail = rest.rpartition(":")
        purpose, ngpus_arg = (head, tail) if tail.isdigit() else (rest, "")
        if jobid in have:
            print("skip (already in ledger):", jobid)
            continue
        row = parse(jobid, ngpus_arg)
        row["purpose"] = purpose
        new.append(row)
    write_header = not LEDGER.exists()
    with open(str(LEDGER), "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        for row in new:
            w.writerow(row)
            print("added:", row["job_id"], row["job_name"], row["node"], row["walltime"], "exit", row["exit_status"])


if __name__ == "__main__":
    main()
