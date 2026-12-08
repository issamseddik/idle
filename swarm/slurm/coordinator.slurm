#!/bin/bash
# Coordinator of a swarm run (registry + router + trainers + dashboard).
# Submitted by swarm/scout.py start (which exports IDLE_ROOT RUN_DIR MODEL_DIR DATA_DIR VENV COORD_ARGS).
#SBATCH --job-name=sw-coord
#SBATCH --nodes=1
#SBATCH --ntasks=1
module load python/3.14.2
source "${VENV:-$IDLE_ROOT/venv}/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
cd "$IDLE_ROOT"
echo "coordinator on $(hostname) job $SLURM_JOB_ID"
python3 swarm/coordinator.py --run-dir "$RUN_DIR" --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" \
    --threads "${SLURM_CPUS_PER_TASK:-8}" $COORD_ARGS
