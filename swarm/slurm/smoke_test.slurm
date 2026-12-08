#!/bin/bash
# Smoke test of the REAL Ministral-8B on ONE gpu-test node (4 x H100, 2 h max):
# coordinator + 4 GPU workers on the same node, 64 sequences, then exit.
# It validates memory planning, GPU kernels, loss values and checkpoint/export,
# before spreading the swarm over many nodes.
#   cd /home/users/iseddik/idle && sbatch swarm/slurm/smoke_test.slurm
#SBATCH --job-name=sw-smoke
#SBATCH --partition=gpu-test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=01:30:00
#SBATCH --output=logs/sw-smoke-%j.out
module load python/3.14.2
IDLE_ROOT=${IDLE_ROOT:-/home/users/iseddik/idle}
source "$IDLE_ROOT/venv/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$IDLE_ROOT"; mkdir -p logs
RUN=runs/smoke_$SLURM_JOB_ID; mkdir -p $RUN/logs
M=models/Ministral-8B-Instruct-2410; D=data/sft_ministral_2048
python3 -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.device_count())"
python3 swarm/coordinator.py --run-dir $RUN --model-dir $M --data-dir $D --max-rows 64 --eval-every 32 \
    --eval-rows 8 --ckpt-every 100000 --target-batch 8 --linger 5 --threads 8 > $RUN/logs/coordinator.out 2>&1 &
CPID=$!
sleep 10
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"     # the GPUs Slurm gave us
for i in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} python3 swarm/worker.py --run-dir $RUN --model-dir $M --threads 4 \
      > $RUN/logs/worker$i.out 2>&1 &
  sleep 20   # let each join before the next: the planner sees the previous spans
done
wait $CPID
echo "=== coordinator"; tail -40 $RUN/logs/coordinator.out
for i in "${!GPUS[@]}"; do echo "=== worker $i"; grep -E "joined|ready|OOM|Error|saved" $RUN/logs/worker$i.out | tail -8; done
# final checkpoint ~32 GB + export ~16 GB on the shared home: set SMOKE_EXPORT=0 to skip the export
if [ "${SMOKE_EXPORT:-1}" = "1" ]; then python3 swarm/export_hf.py --run-dir $RUN && ls -la $RUN/final_model; fi
echo "clean up when happy: rm -rf $RUN"
