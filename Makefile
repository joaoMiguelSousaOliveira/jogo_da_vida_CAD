# Jogo da Vida — IMD1116
# Infraestrutura comum: I/O do grid.bin, geradores, checksum e testes.
#
#   make            compila as ferramentas em bin/ e a biblioteca lib/libgridio.a
#   make test       roda os testes (SIM="comando" para testar outro simulador)
#   make data       gera as sopas usadas nos experimentos em data/
#   make clean
#
# Para usar o I/O comum em outra versão:
#   gcc -Iinclude ... meu.c lib/libgridio.a     (ou compilar common/grid_io.c junto)

CC      ?= gcc
CFLAGS  ?= -O2 -Wall -Wextra -std=c11
CPPFLAGS += -Iinclude

BIN   := bin
LIB   := lib/libgridio.a
TOOLS := gen_soup rle2grid gridsum gridcmp life_ref life_seq
PROGS := $(addprefix $(BIN)/,$(TOOLS)) $(BIN)/test_grid_io

SIZES ?= 1024 4096 8192 16384
SEED  ?= 42
DENS  ?= 0.35

.PHONY: all test data clean bench bench-plot cuda

all: $(PROGS) $(LIB)

$(LIB): common/grid_io.c include/grid_io.h | lib
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o lib/grid_io.o
	ar rcs $@ lib/grid_io.o

$(BIN)/%: tools/%.c common/grid_io.c include/grid_io.h | $(BIN)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< common/grid_io.c -o $@

$(BIN)/test_grid_io: tests/test_grid_io.c common/grid_io.c include/grid_io.h | $(BIN)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< common/grid_io.c -o $@

$(BIN) lib:
	mkdir -p $@

test: all
	./tests/run_tests.sh

data: $(BIN)/gen_soup
	@mkdir -p data; for n in $(SIZES); do \
	  f=data/soup_$${n}.bin; \
	  [ -f $$f ] || $(BIN)/gen_soup -n $$n -d $(DENS) -s $(SEED) -o $$f; \
	done

# Benchmark da versão sequencial (CSV em results/sequencial/)
BENCH_SIZES ?= 128 256 512 1024 2048 4096
BENCH_GENS  ?= 100
BENCH_RUNS  ?= 5

bench: $(BIN)/life_seq
	python3 tools/benchmark_seq.py -s $(BENCH_SIZES) -g $(BENCH_GENS) -r $(BENCH_RUNS)

# Gráficos a partir do CSV (PNGs em results/sequencial/)
bench-plot:
	.venv/bin/python tools/plot_benchmark.py results/sequencial/benchmark_seq.csv -l "Sequencial"

# Versão CUDA (precisa de nvcc; fora do `make` padrão para não quebrar quem não tem GPU).
#   make cuda                       RTX 2060 Super (Turing, sm_75)
#   make cuda CUDA_ARCH=sm_80       A100 (Ampere)
NVCC      ?= nvcc
CUDA_ARCH ?= sm_75

cuda: $(BIN)/life_cuda

$(BIN)/life_cuda: tools/life_cuda.cu $(LIB) include/grid_io.h | $(BIN)
	$(NVCC) -O3 -std=c++14 -arch=$(CUDA_ARCH) $(CPPFLAGS) $< $(LIB) -o $@

clean:
	rm -rf $(BIN) lib
