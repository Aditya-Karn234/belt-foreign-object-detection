# Source in GPU jobs after code/pbs_common.sh (GPU selection rule, docs/DECISIONS.md 2026-10-17):
#     GPU_MIN_FREE_MB=20000 source code/gpu_pick.sh
# Picks a GPU that is idle over several samples (utilisation < GPU_MAX_UTIL % in every sample and
# at least GPU_MIN_FREE_MB free), sets CUDA_VISIBLE_DEVICES to its UUID; waits (GPU_WAIT_S) or exits if none.
# Starts a background monitor that logs the chosen GPU's utilisation, memory and processes every
# GPU_MON_S seconds to logs/gpu_monitor_<jobid>.csv (compute PIDs listed, so other users' processes
# appearing on the same GPU during the job can be detected).
# Also exports YOLO_CONFIG_DIR (Ultralytics settings and font kept in the project).

GPU_MAX_UTIL=${GPU_MAX_UTIL:-10}
GPU_MIN_FREE_MB=${GPU_MIN_FREE_MB:-20000}
GPU_SAMPLES=${GPU_SAMPLES:-5}
GPU_MON_S=${GPU_MON_S:-300}
export YOLO_CONFIG_DIR=/home/jamimamul.10894/coal_gangue_detection_classification/weights/ultralytics_cfg
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# GPU_WAIT_S: if no GPU is idle, recheck every GPU_RETRY_S seconds for up to GPU_WAIT_S seconds before
# giving up (exit 3). Claims: our own jobs record the GPU they chose in logs/gpu_claims/<uuid> (under a
# lock), so two of our jobs starting together cannot take the same GPU before either shows activity.
# Claims of jobs no longer in qstat are treated as stale and removed. A job removes its claim at exit.
GPU_WAIT_S=${GPU_WAIT_S:-0}
GPU_RETRY_S=${GPU_RETRY_S:-120}
_CLAIMS=/home/jamimamul.10894/coal_gangue_detection_classification/logs/gpu_claims
mkdir -p "$_CLAIMS"
_gpu_uuid=""
_wait0=$(date +%s)
while :; do
    exec 9>"$_CLAIMS/.lock"
    flock -w 900 9
    for _c in "$_CLAIMS"/GPU-*; do
        [ -e "$_c" ] || continue
        _cj=$(cat "$_c")
        if [ "$_cj" != "${PBS_JOBID:-none}" ] && ! qstat "$_cj" >/dev/null 2>&1; then
            echo "== gpu_pick: removing stale claim $(basename "$_c") of $_cj"; rm -f "$_c"
        fi
    done
    _gpu_ok=""
    for _i in $(seq 1 "$GPU_SAMPLES"); do
        _now=$(nvidia-smi --query-gpu=uuid,utilization.gpu,memory.free --format=csv,noheader,nounits \
               | awk -F', ' -v u="$GPU_MAX_UTIL" -v m="$GPU_MIN_FREE_MB" '$2 < u && $3 >= m {print $1}')
        if [ "$_i" = 1 ]; then _gpu_ok="$_now"; else _gpu_ok=$(comm -12 <(echo "$_gpu_ok" | sort) <(echo "$_now" | sort)); fi
        [ "$_i" -lt "$GPU_SAMPLES" ] && sleep 2
    done
    for _u in $(echo "$_gpu_ok" | grep .); do
        if [ ! -e "$_CLAIMS/$_u" ]; then _gpu_uuid=$_u; echo "${PBS_JOBID:-none}" > "$_CLAIMS/$_u"; break; fi
    done
    echo "== gpu_pick $(date '+%T'): idle = $(echo $_gpu_ok); claimed by our jobs = $(ls "$_CLAIMS" | paste -sd' '); chosen = ${_gpu_uuid:-none}"
    flock -u 9; exec 9>&-
    [ -n "$_gpu_uuid" ] && break
    if [ $(( $(date +%s) - _wait0 )) -ge "$GPU_WAIT_S" ]; then
        echo "== gpu_pick: no GPU idle (util < ${GPU_MAX_UTIL}% and free >= ${GPU_MIN_FREE_MB} MB in all ${GPU_SAMPLES} samples, unclaimed) after $(( $(date +%s) - _wait0 )) s; exiting"
        nvidia-smi
        exit 3
    fi
    sleep "$GPU_RETRY_S"
done
echo "== gpu_pick: waited $(( $(date +%s) - _wait0 )) s for an idle GPU"
export CUDA_VISIBLE_DEVICES=$_gpu_uuid
echo "== gpu_pick: chosen $(nvidia-smi --query-gpu=index,name,uuid,memory.total --format=csv,noheader -i "$_gpu_uuid")"
echo "== CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

_GPU_MON_FILE=/home/jamimamul.10894/coal_gangue_detection_classification/logs/gpu_monitor_${PBS_JOBID:-none}.csv
echo "time,index,util_pct,mem_used_mb,mem_total_mb,compute_pids" > "$_GPU_MON_FILE"
echo "== job shell PID $$ (this job's python processes are its children)"
(
    while true; do
        _row=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -i "$_gpu_uuid" | tr -d ' ')
        _np=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$_gpu_uuid" 2>/dev/null | tr -d ' ' | paste -sd';')
        echo "$(date '+%F %T'),$_row,$_np" >> "$_GPU_MON_FILE"
        sleep "$GPU_MON_S"
    done
) &
_GPU_MON_PID=$!
disown $_GPU_MON_PID
# chain onto pbs_common's EXIT trap
trap '_rc=$?; kill $_GPU_MON_PID 2>/dev/null; [ "$(cat "$_CLAIMS/$_gpu_uuid" 2>/dev/null)" = "${PBS_JOBID:-none}" ] && rm -f "$_CLAIMS/$_gpu_uuid"; echo "== gpu monitor: $_GPU_MON_FILE ($(($(wc -l < "$_GPU_MON_FILE")-1)) samples; max util $(tail -n +2 "$_GPU_MON_FILE" | cut -d, -f3 | sort -n | tail -1)%)"; (exit $_rc); _pbs_common_exit' EXIT
