# Source near the top of every PBS job script, after cd to the project:
#     source code/pbs_common.sh
# Prints the hardware the job ran on at start, and the PBS resource usage at exit, into the
# job's own log. PBS keeps no job history here, so usage must be captured while the job runs.
# Afterwards, add the job to results/compute_log.csv with code/compute_ledger.py.

_JOB_T0=$(date +%s)
echo "== job ${PBS_JOBID:-none} (${PBS_JOBNAME:-?}) queue ${PBS_QUEUE:-?} host $(hostname)"
echo "== start $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "== cpu model: $(lscpu | sed -n 's/^Model name: *//p'); node cores: $(nproc --all); allocated ncpus: ${NCPUS:-?}"
echo "== node RAM: $(awk '/MemTotal/ {printf "%.1f GB", $2/1048576}' /proc/meminfo)"
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "== GPUs on node:"
    nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version --format=csv,noheader
    echo "== CUDA_VISIBLE_DEVICES at start: ${CUDA_VISIBLE_DEVICES:-unset}"
fi

_pbs_common_exit() {
    local rc=$?
    echo "== end $(date '+%Y-%m-%d %H:%M:%S %Z'); elapsed $(( $(date +%s) - _JOB_T0 )) s; exit code $rc"
    echo "== CUDA_VISIBLE_DEVICES at end: ${CUDA_VISIBLE_DEVICES:-unset}"
    if [ -n "${PBS_JOBID:-}" ]; then
        qstat -f "$PBS_JOBID" 2>/dev/null | grep -E "resources_used|Resource_List\.(select|walltime)|exec_host" || true
    fi
}
trap _pbs_common_exit EXIT
