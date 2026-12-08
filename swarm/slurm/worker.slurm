#!/bin/bash
# One GPU = one swarm worker. Submitted by swarm/scout.py on any GPU partition.
# 5 min before the time limit Slurm sends USR1: the worker saves the units nobody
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
echo "worker on $(hostname) job $SLURM_JOB_ID partition $SLURM_JOB_PARTITION gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
python3 swarm/worker.py --run-dir "$RUN_DIR" --model-dir "$MODEL_DIR" --threads "${SLURM_CPUS_PER_TASK:-4}" $WORKER_ARGS &
PID=$!
trap 'echo "USR1/TERM: graceful leave"; kill -USR1 $PID' USR1 TERM
while kill -0 $PID 2>/dev/null; do wait $PID; done
