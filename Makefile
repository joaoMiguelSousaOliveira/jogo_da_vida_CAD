# Jogo da Vida — IMD1116
# Infraestrutura comum: I/O do grid.bin, geradores, checksum e testes.
#
#   make deps       confere os pré-requisitos de cada alvo (o que falta e como instalar)
#   make            compila as ferramentas em bin/ e a biblioteca lib/libgridio.a
#   make test       testa a life_seq (SIM="comando" para outro simulador) + contrato TIMING
#   make test-asan  suíte da life_seq com AddressSanitizer + UBSan (caminho escalar)
#   make data       gera as sopas usadas nos experimentos em data/
#   make cuda       versão CUDA (precisa de nvcc); make test-cuda para testá-la
#   make experiments  matriz de experimentos (PR 5); make test-experiments
#   make plots      gráficos e tabelas de uma rodada (PR 6); make test-plots
#   make clean
#
# Para usar o I/O comum em outra versão:
#   gcc -Iinclude ... meu.c lib/libgridio.a     (ou compilar common/grid_io.c junto)

CC      ?= gcc
CFLAGS  ?= -O3 -Wall -Wextra -std=c11
CPPFLAGS += -Iinclude
# Flags extras de otimização, ex.: make clean && make OPT=-march=native
# (o make não rastreia mudança de flags: faça `make clean` antes). Não é o padrão
# porque um binário compilado no nó de login pode não rodar no nó de computação.
OPT     ?=

BIN   := bin
LIB   := lib/libgridio.a
TOOLS := gen_soup rle2grid gridsum gridcmp life_ref life_seq
PROGS := $(addprefix $(BIN)/,$(TOOLS)) $(BIN)/test_grid_io $(BIN)/test_life_kernel

SIZES ?= 1024 4096 8192 16384
SEED  ?= 42
DENS  ?= 0.35

.PHONY: all test test-asan test-timing data clean bench bench-plot cuda test-cuda deps

all: $(PROGS) $(LIB)

# O que está instalado e o que falta para cada alvo (ver "Pré-requisitos" no README).
deps:
	@./tools/check_deps.sh

$(LIB): common/grid_io.c include/grid_io.h | lib
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o lib/grid_io.o
	ar rcs $@ lib/grid_io.o

$(BIN)/%: tools/%.c common/grid_io.c include/grid_io.h include/timing.h include/life_kernel.h | $(BIN)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPT) $< common/grid_io.c -o $@

$(BIN)/test_grid_io: tests/test_grid_io.c common/grid_io.c include/grid_io.h | $(BIN)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< common/grid_io.c -o $@

# Teste unitário do kernel: flags de PRODUÇÃO (laço vetorizado) + páginas de guarda.
$(BIN)/test_life_kernel: tests/test_life_kernel.c include/life_kernel.h | $(BIN)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPT) $< -o $@

$(BIN) lib:
	mkdir -p $@

test: all
	./bin/test_life_kernel
	SIM="$${SIM:-./bin/life_seq}" ./tests/run_tests.sh
	SIM="$${SIM:-./bin/life_seq}" ./tests/test_timing.sh
	python3 ./tests/test_timing_lib.py

# Suíte da life_seq com AddressSanitizer + UBSan, com as flags de produção.
# ATENÇÃO: o gcc NÃO vetoriza o laço do kernel quando há -fsanitize (medido), então esta
# suíte não exerce o código vetorizado; quem cobre isso é o bin/test_life_kernel (páginas
# de guarda, binário de produção). Aqui ficam I/O, main e o caminho escalar.
# Exige libasan/libubsan instaladas.
test-asan: all
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPT) -g -fno-omit-frame-pointer -fsanitize=address,undefined \
		-fno-sanitize-recover=all tools/life_seq.c common/grid_io.c -o $(BIN)/life_seq_asan
	SIM=$(BIN)/life_seq_asan ./tests/run_tests.sh

# Contrato de medição (include/timing.h) de qualquer simulador:
#   make test-timing SIM="./bin/life_cuda"
SIM ?= ./bin/life_seq
test-timing: all
	SIM="$(SIM)" ./tests/test_timing.sh

data: $(BIN)/gen_soup
	@mkdir -p data; for n in $(SIZES); do \
	  f=data/soup_$${n}.bin; \
	  [ -f $$f ] || $(BIN)/gen_soup -n $$n -d $(DENS) -s $(SEED) -o $$f; \
	done

# Versão MPI + OpenMP (precisa de mpicc; fora do `make` padrão, como a CUDA).
#   make mpi                        usa o mpicc do PATH
#   make mpi MPICC=/caminho/mpicc   outro wrapper (ex.: Open MPI fora do PATH)
#   make test-mpi                   corretude e contrato TIMING com vários P x T
# Usa o mesmo kernel e as mesmas flags (-O3, OPT) da sequencial, mais -fopenmp.
MPICC ?= mpicc

.PHONY: mpi test-mpi
mpi: $(BIN)/life_mpi_omp

$(BIN)/life_mpi_omp: tools/life_mpi_omp.c common/grid_io.c include/grid_io.h include/timing.h include/life_kernel.h | $(BIN)
	$(MPICC) $(CPPFLAGS) $(CFLAGS) $(OPT) -fopenmp $< common/grid_io.c -o $@

test-mpi: all mpi
	./tests/test_mpi.sh

# Versão OpenMP em GPU (offload; fora do `make` padrão, como a CUDA e o MPI).
#   make omp-gpu                        gcc com offload nvptx. O pacote de offload tem de
#                                       ser da versão do gcc usado: gcc-15-offload-nvptx
#                                       => OMPGPU_CC=gcc-15 se o `gcc` padrão for outro
#   make omp-gpu OMPGPU_CC=nvc OMPGPU_FLAGS="-O3 -mp=gpu -gpu=cc75,cc80"    NVIDIA HPC SDK
#   make test-omp-gpu                   corretude, TIMING e "rodou mesmo na GPU"
# -fno-stack-protector -fcf-protection=none: o gcc do Ubuntu liga as duas por
# padrão, e o código gerado para a GPU (nvptx) não as suporta (__stack_chk_guard
# não existe no dispositivo). Precisam valer no binário todo: o código da GPU
# sai da mesma compilação do host (LTO), e -foffload-options não basta.
# O make não rastreia mudança de flags: apague bin/life_omp_gpu antes de trocar.
OMPGPU_CC    ?= gcc
OMPGPU_FLAGS ?= -O3 -std=c11 -Wall -Wextra -fopenmp -foffload=nvptx-none \
                -fno-stack-protector -fcf-protection=none

.PHONY: omp-gpu test-omp-gpu
omp-gpu: $(BIN)/life_omp_gpu

$(BIN)/life_omp_gpu: tools/life_omp_gpu.c common/grid_io.c include/grid_io.h include/timing.h | $(BIN)
	$(OMPGPU_CC) $(CPPFLAGS) $(OMPGPU_FLAGS) $< common/grid_io.c -o $@

test-omp-gpu: all omp-gpu
	./tests/test_omp_gpu.sh

# Benchmark da versão sequencial (CSV em results/sequencial/).
# Mede compute_ms (sem I/O) da linha TIMING; BENCH_WARMUP execuções são descartadas.
BENCH_SIZES ?= 128 256 512 1024 2048 4096
BENCH_GENS  ?= 100
BENCH_RUNS  ?= 5
BENCH_WARMUP ?= 1

bench: $(BIN)/life_seq
	python3 tools/benchmark_seq.py -s $(BENCH_SIZES) -g $(BENCH_GENS) -r $(BENCH_RUNS) -w $(BENCH_WARMUP)

# Python com matplotlib para os gráficos: o .venv/ do projeto se existir, senão o
# python3 do sistema (sudo apt install python3-matplotlib).
PLOT_PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

# Gráficos a partir do CSV (PNGs em results/sequencial/)
bench-plot:
	$(PLOT_PY) tools/plot_benchmark.py results/sequencial/benchmark_seq.csv -l "Sequencial"

# Matriz de experimentos do PR 5 (CSV, resumo e metadados em
# results/experimentos/<data>_<máquina>_<perfil>/). Perfis (EXP_PROFILE):
#   slides    a rodada da apresentação (padrão dos jobs do NPAD): a completa sem o
#             strong 8192² e sem as 1000 gerações da GPU; sequencial em todos os tamanhos
#   completa  padrão aqui: a matriz inteira, sequencial da GPU em todos os tamanhos e
#             gerações (inclusive 32768² x 1000), para quando o time precisar
#   rapida    tamanhos menores, sequencial da GPU só em 100 gerações; minutos
#   teste     matriz mínima, segundos; testa o script e os gráficos
#   make experiments EXP_PROFILE=rapida
#   make experiments EXP_ARGS="--suite strong weak"   só CPU (opções valem por cima do perfil)
#   make experiments EXP_ARGS="--dry-run"             só lista as configurações
#   make test-experiments                             testes do próprio script
# Precisa dos binários das versões usadas (make mpi, make cuda, make omp-gpu).
# No NPAD: jobs/npad_cpu.sbatch e jobs/npad_gpu.sbatch.
EXP_PROFILE ?= completa
EXP_ARGS ?=

.PHONY: experiments test-experiments
experiments: all
	python3 tools/run_experiments.py --profile $(EXP_PROFILE) $(EXP_ARGS)

test-experiments: all mpi
	./tests/test_experiments.sh

# Gráficos e tabelas do PR 6 a partir de uma rodada (padrão: a mais recente fora do perfil teste).
#   make plots                                        PNGs + tabelas.md em <rodada>/figuras/
#   make plots PLOT_RUN=results/experimentos/<rodada> PLOT_ARGS="--format png svg"
#   make test-plots                                   testes do script de gráficos
PLOT_RUN ?=
PLOT_ARGS ?=
.PHONY: plots test-plots
plots:
	$(PLOT_PY) tools/plot_experiments.py $(PLOT_RUN) $(PLOT_ARGS)

test-plots:
	PLOT_PY="$(PLOT_PY)" ./tests/test_plots.sh

# Versão CUDA (precisa de nvcc; fora do `make` padrão para não quebrar quem não tem GPU).
#   make cuda                       SASS para sm_75 (RTX 2060 Super) e sm_80 (A100) + PTX
#                                   compute_80 (JIT em GPUs mais novas): roda nas duas GPUs.
#                                   Exige CUDA >= 11.0 (1ª versão com sm_80)
#   make cuda CUDA_ARCH=native      só a GPU desta máquina (CUDA >= 11.6)
#   make cuda CUDA_ARCH=sm_75       só Turing (toolkits CUDA 10.x)
#   make cuda CUDA_ARCH=sm_80       só uma arquitetura
#   make cuda CUDA_CCBIN=g++-13     compilador host (se o g++ padrão for novo demais
#                                   para a versão do nvcc)
# O make não rastreia mudança de flags: faça `make clean` (ou apague bin/life_cuda) antes.
NVCC       ?= nvcc
NVCCFLAGS  ?= -O3 -std=c++14
CUDA_ARCH  ?=
CUDA_CCBIN ?=
CUDA_GENCODE := $(if $(CUDA_ARCH),-arch=$(CUDA_ARCH),\
	-gencode arch=compute_75,code=sm_75 \
	-gencode arch=compute_80,code=sm_80 \
	-gencode arch=compute_80,code=compute_80)

cuda: $(BIN)/life_cuda

$(BIN)/life_cuda: tools/life_cuda.cu $(LIB) include/grid_io.h include/timing.h | $(BIN)
	$(NVCC) $(NVCCFLAGS) $(CUDA_GENCODE) $(if $(CUDA_CCBIN),-ccbin $(CUDA_CCBIN)) \
		$(CPPFLAGS) $< $(LIB) -o $@

# Testes da CUDA (as duas variantes): corretude, contrato TIMING, extinção e gens=0.
test-cuda: all cuda
	./tests/test_cuda.sh

clean:
	rm -rf $(BIN) lib
