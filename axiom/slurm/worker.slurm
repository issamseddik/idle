#!/bin/bash
# One Slurm job per NODE, holding k GPUs = k swarm workers (one process per GPU),
# or, with SWARM_DEVICE=cpu, one CPU worker on a CPU-only node.
# Packing GPUs into one job matters because the cluster limits the number of jobs
# per user (AssocMaxJobsLimit), not the number of GPUs. Submitted by axiom/scout.py.
# 5 min before the time limit Slurm sends USR1: every worker saves the units nobody
# else holds, tells the coordinator it leaves, and exits cleanly.
#SBATCH --job-name=sw-w
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --signal=B:USR1@300
module load python/3.14.2
source "${VENV:-$IDLE_ROOT/venv}/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$IDLE_ROOT"

if [ "${SWARM_DEVICE:-}" = "cpu" ]; then
  # CPU node: ONE worker using every core of the job and its RAM (fp32 training in host memory)
  THREADS=${SLURM_CPUS_PER_TASK:-8}
  export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
  echo "job $SLURM_JOB_ID on $(hostname) ($SLURM_JOB_PARTITION): CPU worker, $THREADS cores, ${SWARM_MEM_GB} GB"
  python3 axiom/worker.py --run-dir "$RUN_DIR" --model-dir "$MODEL_DIR" --device cpu \
      --threads "$THREADS" --mem-gb "${SWARM_MEM_GB:-32}" $WORKER_ARGS 2>&1 &
  P=$!
  trap 'echo "USR1/TERM: the CPU worker leaves gracefully"; kill -USR1 $P 2>/dev/null' USR1 TERM
  while kill -0 "$P" 2>/dev/null; do wait "$P"; done
  echo "CPU worker of job $SLURM_JOB_ID exited"
  exit 0
fi

IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
N=${#GPUS[@]}
THREADS=$(( ${SLURM_CPUS_PER_TASK:-4} / N )); [ "$THREADS" -lt 1 ] && THREADS=1
echo "job $SLURM_JOB_ID on $(hostname) ($SLURM_JOB_PARTITION): $N GPU(s) -> $N worker(s), $THREADS threads each"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

PIDS=()
for i in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} python3 axiom/worker.py --run-dir "$RUN_DIR" --model-dir "$MODEL_DIR" \
      --threads "$THREADS" $WORKER_ARGS > >(sed -u "s/^/[gpu$i] /") 2>&1 &
  PIDS+=($!)
  sleep 5      # join one after the other: the planner sees the spans already given
done

leave() { echo "USR1/TERM: all workers leave gracefully"; for p in "${PIDS[@]}"; do kill -USR1 "$p" 2>/dev/null; done; }
trap leave USR1 TERM
# wait for every worker (wait returns early when a trapped signal arrives)
for p in "${PIDS[@]}"; do
  while kill -0 "$p" 2>/dev/null; do wait "$p"; done
done
echo "all workers of job $SLURM_JOB_ID exited"
