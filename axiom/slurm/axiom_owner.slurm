#!/bin/bash
# The model owner of an Axiom run on free capacity that holds the whole model (GPUs of one node, or a CPU node):
# owner.py (calibration, approval, protocol, PoTS replays on the head). It trains nothing itself.
# The leader host (the leader identities, which recruit the idle workers into pipelines) runs here as a
# separate process, for convenience: it only relays activations, no model.
# Submitted by axiom/launch.py (exports IDLE_ROOT RUN_DIR VENV OWNER_ARGS LEADER_ARGS). Resubmit with
# `launch.py owner`: the run resumes from its ledger.
#SBATCH --job-name=ax-owner
#SBATCH --nodes=1
#SBATCH --ntasks=1
module load python/3.14.2
source "${VENV:-$IDLE_ROOT/venv}/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$IDLE_ROOT"
echo "owner job $SLURM_JOB_ID on $(hostname)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null
T=$(( ${SLURM_CPUS_PER_TASK:-8} - 2 )); [ "$T" -lt 1 ] && T=1
rm -f "$RUN_DIR/leaders.json"
CUDA_VISIBLE_DEVICES= python3 axiom/leader_host.py --run-dir "$RUN_DIR" $LEADER_ARGS > >(sed -u "s/^/[leaders] /") 2>&1 &
LH=$!
python3 axiom/owner.py --run-dir "$RUN_DIR" --replay-threads "$T" $OWNER_ARGS
echo "owner exited ($?)"
kill $LH 2>/dev/null
