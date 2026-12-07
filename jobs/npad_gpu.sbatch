#!/bin/bash -l
# Experimentos de GPU (CUDA basic/tiled e OpenMP-GPU, com a sequencial de baseline) no NPAD.
#
#   sbatch jobs/npad_gpu.sbatch                                   (na raiz do repositório)
#   sbatch --export=ALL,EXP_PROFILE=teste jobs/npad_gpu.sbatch     ensaio curto (minutos)
#   sbatch --export=ALL,EXP_PROFILE=completa jobs/npad_gpu.sbatch  matriz inteira (sem cortes)
#
# Perfil padrão: slides, a rodada que vai para a apresentação (ver os perfis no README).
#   sbatch --partition=gpu-8-v100 jobs/npad_gpu.sbatch             outra GPU (V100)
#
# A conta SLURM NÃO fica no repositório: defina SBATCH_ACCOUNT no ~/.bashrc do NPAD
# (ou passe sbatch -A <conta>). Ver a seção NPAD do README.
# Partição padrão: gpu-4-a100 (A100, sm_80). Os binários são compilados no próprio nó,
# para a compute capability da GPU alocada (nvidia-smi). Pede 1 GPU e 8 núcleos, sem
# --exclusive: o nó tem 4 GPUs e costuma estar compartilhado. A sequencial (baseline)
# roda no mesmo nó, então outros jobs nele podem afetar o tempo dela: o meta.json
# registra o nó e o log do job, o squeue do momento.
# Perfil slides: a sequencial em todos os N (até 32768²), com 10 e 100 gerações. O perfil
# completa acrescenta 1000 gerações, inclusive 32768² x 1000 (~2,6 min por execução da
# sequencial na máquina de desenvolvimento, x 7): ~3 vezes o tempo.
# Memória: 32768² usa 1 GiB por grade (2 na GPU, 1 a 2 no host).
#SBATCH --job-name=life-gpu
#SBATCH --partition=gpu-4-a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00             # a partição gpu-4-a100 pode cancelar jobs após 6 h
#SBATCH --output=life-gpu-%j.out

set -euo pipefail
SUBMIT="${SLURM_SUBMIT_DIR:-$PWD}"

# Não há `git` nos nós de computação: o commit vem direto de .git, para o meta.json; se a
# árvore tinha mudanças não commitadas fica "desconhecido" (EXP_DIRTY=0/1 no sbatch informa).
head_ref="$(cat "$SUBMIT/.git/HEAD")"
if [[ $head_ref == ref:* ]]; then
    ref="${head_ref#ref: }"
    EXP_COMMIT="$(cat "$SUBMIT/.git/$ref" 2>/dev/null ||
                  awk -v r="$ref" '$2 == r { print $1 }' "$SUBMIT/.git/packed-refs" 2>/dev/null || true)"
else
    EXP_COMMIT="$head_ref"
fi
export EXP_COMMIT

# Cópia de trabalho própria deste job: jobs simultâneos não apagam o bin/ um do outro.
# results/ e data/ continuam compartilhados (sopas e cache de referência são gravados de
# forma atômica).
WORK="$SUBMIT/.work/${SLURM_JOB_ID:-$$}"
mkdir -p "$WORK" "$SUBMIT/results" "$SUBMIT/data"
trap 'rm -rf "$WORK"' EXIT
shopt -s dotglob
for e in "$SUBMIT"/*; do
    case "${e##*/}" in
        .git | .work | results | data | bin | lib | .venv | life-*.out) ;;
        *) cp -a "$e" "$WORK/" ;;
    esac
done
ln -s "$SUBMIT/results" "$WORK/results"
ln -s "$SUBMIT/data" "$WORK/data"
cd "$WORK"
echo "commit ${EXP_COMMIT:0:7}, nó $(hostname -s), cópia em $WORK"

nvidia-smi
CC_GPU="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)"
echo "compute capability: sm_${CC_GPU}"
squeue -w "$(hostname -s)" || true

# Base e sequencial: gcc 14.2.
module purge
module load compilers/gnu/14.2.0 softwares/python/3.13.7-gnu8
make

# CUDA: o nvcc 12.6 recusa gcc > 13; usa o gcc 8.5 do sistema como compilador host.
module load compilers/nvidia/cuda/12.6
make cuda CUDA_ARCH="sm_${CC_GPU}" CUDA_CCBIN=/usr/bin/g++

# OpenMP-GPU: o gcc 14.2 do NPAD não tem offload; usa o nvc do NVIDIA HPC SDK. O
# cuda12.6 explícito é necessário: no nó de login não há driver para o nvc escolher.
module purge
module load compilers/nvidia/nvhpc/24.11 softwares/python/3.13.7-gnu8
make omp-gpu OMPGPU_CC=nvc OMPGPU_FLAGS="-O3 -mp=gpu -gpu=cc${CC_GPU},cuda12.6"

nvc --version | sed -n 2p; nvcc --version | tail -2 | head -1

# Para o meta.json (make -n -B) registrar os comandos de compilação usados aqui.
export CUDA_ARCH="sm_${CC_GPU}" CUDA_CCBIN=/usr/bin/g++ OMPGPU_CC=nvc \
       OMPGPU_FLAGS="-O3 -mp=gpu -gpu=cc${CC_GPU},cuda12.6"
python3 tools/run_experiments.py --profile "${EXP_PROFILE:-slides}" --suite gpu ${EXP_ARGS:-}
