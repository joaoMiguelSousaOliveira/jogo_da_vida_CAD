#!/bin/bash
# Experimentos de GPU (CUDA basic/tiled e OpenMP-GPU, com a sequencial de baseline) no NPAD.
#
#   sbatch jobs/npad_gpu.sbatch                       (na raiz do repositório)
#   sbatch --export=ALL,EXP_ARGS="--gpu-sizes 1024 4096 16384" jobs/npad_gpu.sbatch
#
# A CONFIRMAR no NPAD antes do primeiro uso: partição de GPU, sintaxe do --gres,
# limite de tempo e módulos (CUDA, compilador com offload OpenMP).
# Perfil completa (padrão): a sequencial (baseline) é medida em todos os tamanhos e
# gerações, inclusive 32768² x 1000 (~2,6 min por execução na máquina de
# desenvolvimento, x 7 com aquecimento e referência): a suíte gpu inteira foi estimada
# em ~45 min lá. Memória: 32768² usa 1 GiB por grade (2 na GPU, 1 a 2 no host).
#SBATCH --job-name=life-gpu
#SBATCH --partition=CONFIRMAR        # A CONFIRMAR: o sbatch recusa até trocar
#SBATCH --nodes=1
#SBATCH --gres=gpu:1                 # A CONFIRMAR
#SBATCH --exclusive
#SBATCH --time=04:00:00              # A CONFIRMAR
#SBATCH --output=life-gpu-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

# module purge
# module load cuda/XX gcc/YY          # A CONFIRMAR
# Offload OpenMP: gcc com nvptx (OMPGPU_CC) ou NVIDIA HPC SDK, ver README.
export OMPGPU_CC="${OMPGPU_CC:-gcc}"

make && make cuda && make omp-gpu OMPGPU_CC="$OMPGPU_CC"
nvidia-smi

python3 tools/run_experiments.py --suite gpu ${EXP_ARGS:-}
