#!/usr/bin/env bash
# Confere os pré-requisitos de cada parte do projeto e diz o que falta (make deps).
#
#   tools/check_deps.sh
#
# Para cada ferramenta: versão encontrada ou o pacote que instala (Ubuntu/Debian) e os
# alvos do make que dependem dela. Termina com 1 só se faltar o básico (make, gcc,
# python3); as partes opcionais (MPI, CUDA, OpenMP-GPU, gráficos) só geram aviso.
# Respeita as mesmas variáveis do Makefile: MPICC, NVCC, CUDA_CCBIN, OMPGPU_CC, PLOT_PY.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
missing_base=0
row() { printf '  %-7s %-24s %s\n' "$1" "$2" "$3"; }
ver() { "$@" 2>&1 | head -1; }

echo "Básico (make, make test, make data):"
for t in make gcc python3; do
    if command -v "$t" >/dev/null; then row ok "$t" "$(ver "$t" --version)"
    else row FALTA "$t" "sudo apt install make gcc python3"; missing_base=1; fi
done
if timeout -k 1 5 true 2>/dev/null; then row ok "timeout -k" "coreutils (suítes de MPI)"
else row FALTA "timeout -k" "coreutils GNU (as suítes usam timeout -k)"; fi
if echo 'int main(void){return 0;}' | gcc -x c -fsanitize=address,undefined -o /dev/null - 2>/dev/null; then
    row ok "ASan/UBSan" "make test-asan"
else row aviso "ASan/UBSan" "make test-asan: sudo apt install libasan8 libubsan1"; fi

echo "MPI + OpenMP (make mpi, make test-mpi, suítes strong/weak):"
MPICC="${MPICC:-mpicc}"
if command -v "$MPICC" >/dev/null; then
    row ok "$MPICC" "$(ver "$MPICC" --version)"
    launcher="$(dirname "$(command -v "$MPICC")")/mpirun"
    [ -x "$launcher" ] || launcher="$(command -v mpirun || true)"
    if [ -n "$launcher" ]; then row ok "mpirun" "$(ver "$launcher" --version) ($launcher)"
    else row FALTA "mpirun" "mesmo MPI do $MPICC"; fi
else
    row aviso "$MPICC" "sudo apt install openmpi-bin libopenmpi-dev (ou MPICC=/caminho/mpicc)"
fi
if command -v taskset >/dev/null; then row ok "taskset" "util-linux (afinidade nos experimentos)"
else row aviso "taskset" "sudo apt install util-linux (sem ele os experimentos não fixam o núcleo)"; fi

echo "CUDA (make cuda, make test-cuda, suíte gpu):"
NVCC="${NVCC:-nvcc}"
if command -v "$NVCC" >/dev/null; then
    row ok "$NVCC" "$("$NVCC" --version | grep -o 'release [0-9.]*')"
    # o nvcc recusa compiladores host novos demais para a sua versão: testa compilando
    host="${CUDA_CCBIN:-g++}"
    cu="$(mktemp --suffix=.cu)"
    if echo 'int main(){return 0;}' > "$cu" && \
       "$NVCC" -ccbin "$host" -o /dev/null "$cu" >/dev/null 2>&1; then
        row ok "host do nvcc" "$host ($(ver "$host" -dumpfullversion))"
    else
        row aviso "host do nvcc" "$host recusado pelo nvcc: use make cuda CUDA_CCBIN=g++-13 (sudo apt install g++-13)"
    fi
    rm -f "$cu"
else
    row aviso "$NVCC" "sudo apt install nvidia-cuda-toolkit (ou o toolkit da NVIDIA)"
fi
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
    row ok "GPU" "$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
else
    row aviso "GPU" "nvidia-smi sem GPU (no WSL o driver é o do Windows)"
fi

echo "OpenMP em GPU (make omp-gpu, make test-omp-gpu):"
OMPGPU_CC="${OMPGPU_CC:-gcc}"
if echo 'int main(void){int x=0;
#pragma omp target map(tofrom:x)
x=1; return !x;}' | "$OMPGPU_CC" -x c -fopenmp -foffload=nvptx-none -fno-stack-protector \
        -fcf-protection=none -o /dev/null - >/dev/null 2>&1; then
    row ok "offload nvptx" "$OMPGPU_CC ($(ver "$OMPGPU_CC" -dumpfullversion))"
else
    gv="$("$OMPGPU_CC" -dumpversion 2>/dev/null | cut -d. -f1)"
    row aviso "offload nvptx" "sudo apt install gcc-${gv:-N}-offload-nvptx (mesma versão do $OMPGPU_CC; ou OMPGPU_CC=gcc-15)"
fi

echo "Gráficos (make plots, make test-plots, make bench-plot):"
PLOT_PY="${PLOT_PY:-$( [ -x "$ROOT/.venv/bin/python" ] && echo "$ROOT/.venv/bin/python" || echo python3)}"
if "$PLOT_PY" -c 'import matplotlib' 2>/dev/null; then
    row ok "matplotlib" "$("$PLOT_PY" -c 'import matplotlib; print(matplotlib.__version__)') ($PLOT_PY)"
else
    row aviso "matplotlib" "sudo apt install python3-matplotlib (ou pip install -r requirements.txt num venv)"
fi

echo
if [ "$missing_base" -ne 0 ]; then echo "Falta o básico: instale antes de rodar make."; exit 1; fi
echo "Básico ok. Itens 'aviso' só afetam os alvos listados ao lado."
