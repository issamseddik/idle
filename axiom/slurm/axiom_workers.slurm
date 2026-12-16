#!/bin/bash
# Idle workers of an Axiom run: one stage process per GPU of this node, with no units loaded. A leader recruits
# them into its pipeline (op 'load': units [a, b) in bf16 on Ampere+, fp32 otherwise or if the run forces it).
# Submitted by axiom/launch.py (exports IDLE_ROOT RUN_DIR VENV MODEL_DIR HPARAMS).
#SBATCH --job-name=ax-workers
#SBATCH --nodes=1
#SBATCH --ntasks=1
module load python/3.14.2
source "${VENV:-$IDLE_ROOT/venv}/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$IDLE_ROOT"
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
N=${#GPUS[@]}
T=$(( ${SLURM_CPUS_PER_TASK:-4} / N )); [ "$T" -lt 1 ] && T=1
H=$(hostname -s)
echo "worker job $SLURM_JOB_ID on $H: $N idle worker(s)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
PIDS=(); FILES=()
for i in "${!GPUS[@]}"; do
  F="$RUN_DIR/workers/$H-g${GPUS[$i]}.addr"
  # another job of this run on the same node may have registered the same GPU number (each job counts from 0)
  [ -e "$F" ] && F="$RUN_DIR/workers/$H-j$SLURM_JOB_ID-g${GPUS[$i]}.addr"
  FILES+=("$F")
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} python3 axiom/stage.py --model-dir "$MODEL_DIR" --hparams "$HPARAMS" \
      --threads "$T" --addr-file "$F" > >(sed -u "s/^/[g${GPUS[$i]}] /") 2>&1 &
  PIDS+=($!)
done
trap 'kill ${PIDS[*]} 2>/dev/null; rm -f "${FILES[@]}"' TERM USR1 EXIT
for p in "${PIDS[@]}"; do while kill -0 "$p" 2>/dev/null; do wait "$p"; done; done
echo "workers of job $SLURM_JOB_ID exited"
