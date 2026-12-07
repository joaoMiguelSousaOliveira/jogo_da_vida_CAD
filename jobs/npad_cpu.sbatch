#!/bin/bash
# Experimentos de CPU (escalabilidade forte e fraca) no NPAD.
#
#   sbatch jobs/npad_cpu.sbatch                       (na raiz do repositório)
#   sbatch --export=ALL,EXP_ARGS="--suite strong" jobs/npad_cpu.sbatch
#
# A CONFIRMAR no NPAD antes do primeiro uso: nome da partição, limite de tempo da
# fila e nomes dos módulos (ver `module avail`). O nó precisa ser EXCLUSIVO: outra
# carga no mesmo nó invalida a escalabilidade.
#SBATCH --job-name=life-cpu
#SBATCH --partition=CONFIRMAR        # A CONFIRMAR: o sbatch recusa até trocar
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=04:00:00              # A CONFIRMAR (limite da fila)
#SBATCH --output=life-cpu-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

# module purge
# module load gcc/XX openmpi/YY       # A CONFIRMAR: os mesmos usados no `make mpi`

# Compila no nó de computação (o binário fica com as instruções desta CPU só se
# OPT=-march=native for passado; o padrão é portátil).
make && make mpi

# srun em vez de mpirun: o SLURM já reservou o nó e conhece o cpuset; cada rank
# fica preso a {threads} núcleos. Para usar o mpirun do Open MPI, troque por
#   --mpi-launch "mpirun -np {procs} --map-by slot:PE={threads} --bind-to core"
python3 tools/run_experiments.py --suite strong weak \
    --mpi-launch "srun -n {procs} -c {threads} --cpu-bind=cores" \
    ${EXP_ARGS:-}
