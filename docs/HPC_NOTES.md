# HPC notes (lessons, for the methods appendix)

- PBS writes a job's output to its -o file only when the job finishes. An empty or old log does not mean the job is stuck.
- The -o directory must exist before qsub. If it does not, the job disappears with no clear error.
- Scripts must use Unix line endings. CRLF breaks bash and PBS (fix with sed -i 's/\r$//' file).
- Compute nodes cannot resolve external hosts (zenodo.org, doi.org). Downloads run on the login node only with administrator approval.
- curl is available on the login node and compute nodes; wget is not available on compute nodes.
- Login node: run only light work (listings, small reads). Checksums and archive tests run inside PBS jobs.
- GPU node rachel-gpu: 2 x NVIDIA L40, driver 555.42.02, CUDA 12.5. Jobs may see both GPUs even when only one is requested; confirm GPU assignment before training.
- Python: login-node python3 is 3.6.8 (end-of-life). Training uses env311 (conda, Python 3.11.17) via its full interpreter path.
- (2026-11-24) PBS here keeps no job history: qstat -x fails after a job ends. Resource usage of finished jobs is in the server logs (tracejob -n DAYS JOBID), which rotate. code/pbs_common.sh records usage inside each job; code/compute_ledger.py copies server-log data into results/compute_log.csv.
- (2026-11-24) Server logs do not record GPU requests (exec_vnode omits ngpus).
- (2026-11-24) Cluster: login node rachel (Intel Xeon Gold 6326 @ 2.90 GHz, 64 logical CPUs). Compute nodes rachel-n1 to rachel-n10: 48 cores and about 251 GB RAM each (pbsnodes). rachel-gpu: 48 cores, about 503 GB RAM, 2 x NVIDIA L40 (46 GB each), but PBS advertises ngpus = 1, so a job's request does not bind it to a card; hence the idle-GPU selection rule. Compute-node CPU models are logged by pbs_common.sh in each job.
