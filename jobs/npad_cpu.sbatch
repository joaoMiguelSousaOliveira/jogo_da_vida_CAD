#!/bin/bash -l
# Experimentos de CPU (escalabilidade forte e fraca) no NPAD.
#
#   sbatch jobs/npad_cpu.sbatch                                   (na raiz do repositório)
#   sbatch --export=ALL,EXP_PROFILE=teste jobs/npad_cpu.sbatch     ensaio curto (minutos)
#   sbatch --export=ALL,EXP_PROFILE=completa jobs/npad_cpu.sbatch  matriz inteira (sem cortes)
#   sbatch --nodes=2 jobs/npad_cpu.sbatch                          2 nós: ranks divididos entre eles
#
# Perfil padrão: slides, a rodada que vai para a apresentação (ver os perfis no README).
#   sbatch --export=ALL,EXP_ARGS="--suite strong" jobs/npad_cpu.sbatch
#
# Nó amd-512: 2 x AMD de 64 núcleos (128 físicos, 256 com SMT), 512 GB. --exclusive: outra
# carga no mesmo nó invalida a escalabilidade. Com --nodes=K, toda configuração usa os K
# nós (P múltiplo de K, P/K ranks por nó), pela InfiniBand; a rodada sai em *_Knos. A QOS da conta (preempt) permite que o
# job seja interrompido; o raw.csv é gravado a cada execução, então o que rodou fica.
# "#!/bin/bash -l": o `module` do NPAD (Lmod) só existe em shell de login.
# A conta SLURM NÃO fica no repositório: defina SBATCH_ACCOUNT no ~/.bashrc do NPAD
# (ou passe sbatch -A <conta>). Ver a seção NPAD do README.
#SBATCH --job-name=life-cpu
#SBATCH --partition=amd-512
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=128        # slots do mpirun = núcleos físicos
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=life-cpu-%j.out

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

# Testado no nó de login em 07/12/2026. O Open MPI 5.0.10 do NPAD não linka (falta a
# libxpmem); o 4.1.8 é da mesma série usada no desenvolvimento (4.1.6).
module purge
module load compilers/gnu/14.2.0 libraries/openmpi/4.1.8-gnu8 softwares/python/3.13.7-gnu8

# Compila no nó de computação (cópia limpa: nada de binário antigo).
make
make mpi
make deps || true

NODES="${SLURM_JOB_NUM_NODES:-1}"
CORES=$((128 * NODES))
if [ "$NODES" -gt 1 ]; then
    # {ppn} = P / nós: os ranks se dividem igualmente entre os nós
    LAUNCH="mpirun -np {procs} --map-by ppr:{ppn}:node:PE={threads} --bind-to core"
else
    LAUNCH="mpirun -np {procs} --map-by slot:PE={threads} --bind-to core"
fi
echo "nós: $NODES (${SLURM_JOB_NODELIST:-?}); lançador: $LAUNCH"

# Evidência de binding no log do job (o run_experiments descarta a saída dos ranks):
# onde o mpirun prende cada rank em três divisões típicas (MPI puro, híbrido, 1 rank por
# nó), e em quantos ranks cada nó ficou.
for pt in "$CORES:1" "$((16 * NODES)):8" "$NODES:128"; do
    p="${pt%:*}"; t="${pt#*:}"
    l="${LAUNCH//\{procs\}/$p}"; l="${l//\{threads\}/$t}"; l="${l//\{ppn\}/$((p / NODES))}"
    echo "== binding P=$p T=$t: $l"
    { $l --report-bindings true 2>&1 || echo "(report-bindings falhou; seguindo)"; } |
        sed -n '1,2p;$p'
    { $l hostname 2>&1 || true; } | sort | uniq -c | sed 's/^/   ranks por nó: /'
done

python3 tools/run_experiments.py --profile "${EXP_PROFILE:-slides}" --suite strong weak \
    --nodes "$NODES" --mpi-launch "$LAUNCH" ${EXP_ARGS:-}
