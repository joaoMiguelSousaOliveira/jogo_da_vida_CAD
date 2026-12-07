# Jogo da Vida de Conway — IMD1116 (Computação de Alto Desempenho)

Simulação do Jogo da Vida (B3/S23, vizinhança de Moore, fronteira toroidal) em
quatro versões — sequencial, MPI + OpenMP, OpenMP em GPU e CUDA — como problema BSP.

Este README descreve a **infraestrutura comum de dados e validação**
(responsável: Rodrigo), que todas as versões usam.

```
include/grid_io.h      header comum de I/O (formato grid.bin, checksum, partição em faixas)
include/timing.h       contrato de medição: relógio e linha TIMING (todas as versões)
common/grid_io.c       implementação (também empacotada em lib/libgridio.a)
tools/gen_soup.c       gerador de sopa aleatória com semente fixa
tools/rle2grid.c       conversor de padrões RLE (LifeWiki/Golly) -> grid.bin
tools/gridsum.c        checksum + população + dimensões (+ desenho ASCII)
tools/gridcmp.c        comparação bit a bit entre duas grades
tools/life_ref.c       oráculo de teste (implementação ingênua, NÃO é o baseline)
tools/life_seq.c       **versão sequencial baseline (double buffering, fronteira toroidal)**
patterns/*.rle         glider, block, beehive, blinker, toad, beacon, pulsar,
                       pentadecathlon, Gosper glider gun
patterns/fetch_large.sh baixa e converte o OTCA metapixel (demonstração)
tests/run_tests.sh     testes com padrões conhecidos + comparação com o oráculo
tests/validate.sh      validação cruzada referência x candidata (checksum)
tests/test_grid_io.c   testes unitários do header de I/O
tests/test_timing.sh   verifica o contrato TIMING de qualquer simulador
tests/test_timing_lib.py testes unitários do validador (inclui NaN/infinito)
tools/timing_lib.py    parser/validador da linha TIMING (usado pelo benchmark e pelos testes)
```

## Compilação

```bash
sudo apt install make        # se ainda não tiver
make                         # ferramentas em bin/, biblioteca em lib/libgridio.a
make test                    # testa a life_seq e o contrato TIMING (SIM=... para outra versão)
make test-asan               # idem com AddressSanitizer + UBSan
make data                    # gera data/soup_{1024,4096,8192,16384}.bin (d=0.35, semente 42)
make data SIZES=32768        # 32768² (1 GiB) se houver disco/memória
```

## Versão sequencial (baseline oficial de speedup)

A versão sequencial está em `tools/life_seq.c` e compila para `bin/life_seq`. **É o denominador
de todo speedup e eficiência do projeto**, então precisa ser um baseline justo: um único thread,
mas com o kernel escrito para o compilador vetorizar (SIMD dentro de um core). O kernel fica em
`include/life_kernel.h` e é compartilhado com as versões de CPU paralelas (o MPI+OpenMP reaproveita
a mesma função de linha), de modo que a comparação mede paralelismo e não diferença de kernel. O
oráculo `bin/life_ref` continua ingênuo de propósito, só para conferir corretude.

```bash
make                                                       # compila (inclui life_seq)
./bin/life_seq <entrada.bin> <saida.bin> <geracoes>        # executa
./bin/life_seq data/soup_1024.bin saida.bin 100            # exemplo

make test                                                  # 46 testes de corretude + contrato TIMING
make test-asan                                             # idem sob AddressSanitizer + UBSan
tests/validate.sh ./bin/life_seq ./bin/life_ref 100 1024 4096   # validação cruzada vs oráculo
```

**Por que o kernel é assim** (medido; `include/life_kernel.h` documenta cada decisão): o interior da
linha não tem nenhum desvio (o wrap toroidal só é tratado nas colunas 0 e w−1) e a soma dos 8
vizinhos é acumulada em `uint8_t`. Somar em `int` também vetoriza, mas em lanes de 32 bits, e roda
~4x mais devagar.

**Resultado** (MCUPS = milhões de células atualizadas por segundo; mediana de 6 execuções, 1
aquecimento descartado; checksums idênticos nas três colunas em todos os tamanhos):

| N (grade N×N) | gerações | baseline anterior | **novo** (`-O3`) | novo + `-march=native` |
|---:|---:|---:|---:|---:|
| 256 | 4577 | 516 | **7654** (14,8x) | 7216 |
| 1024 | 286 | 414 | **8128** (19,6x) | 8591 |
| 2048 | 71 | 354 | **8654** (24,5x) | 9133 |
| 4096 | 17 | 233 | **5435** (23,3x) | 6594 |

Medido numa VM de 1 vCPU (Xeon 2,3 GHz, SSE2/AVX2 disponíveis) cujo L3 reportado é de 504 MiB:
**até N=4096 tudo cabe em cache**, então os números absolutos são otimistas frente a um nó em que a
grade vem da DRAM. O ganho relativo é o dado útil; refaça a tabela no ambiente de execução
(`make bench`) antes de usá-la nos slides.

**Flags:** o padrão é `-O3` (alvo `x86-64` genérico, vetores de 16 bytes). `-march=native` rende
pouco a mais aqui e **não é padrão**: um binário compilado no nó de login pode não rodar no nó de
computação. Para uso local: `make clean && make OPT=-march=native`. A auto-vetorização do compilador
é aceita como parte do baseline de um único thread e deve ser citada no relatório.

## Contrato de medição (linha `TIMING`)

Todas as versões imprimem **no stderr exatamente uma linha** `TIMING` (formato e regras
completos em `include/timing.h`); o stdout continua só com `checksum <hex>`:

```
TIMING version=seq w=1024 h=1024 gens=100 gens_run=100 procs=1 threads=1 read_ms=.. h2d_ms=..
       compute_ms=.. d2h_ms=.. write_ms=.. total_ms=..   [extras opcionais key=value]
```

| Campo | Significado |
|---|---|
| `compute_ms` | **só o laço de gerações** (no MPI inclui halo e redução; em GPU, após sincronizar). É a base de speedup e eficiência |
| `h2d_ms` / `d2h_ms` | cópias host↔dispositivo (0 em versões de CPU) |
| `read_ms` / `write_ms` | I/O de arquivo (no MPI, inclui scatter/gather) |
| `total_ms` | início ao fim do programa |
| `procs` / `threads` | processos MPI e threads OpenMP (1 quando não se aplica) |

No MPI só o rank 0 imprime e `compute_ms` é o **máximo** entre os ranks. Para comparar versões
use sempre `compute_ms` (e mostre `h2d_ms + d2h_ms` à parte nas versões com GPU). Para uma
medida independente do tamanho, `tools/timing_lib.py` calcula **MCUPS** (milhões de células
atualizadas por segundo): `w·h·gens_run / compute_ms / 1000`.

```bash
make test-timing                              # valida o contrato da life_seq
make test-timing SIM="./bin/life_cuda"        # Após PR 4
SIM="mpirun -np 4 ./bin/life_mpi_omp" tests/test_timing.sh   # Após PR 2
```

## Benchmark e gráficos (versão sequencial)

O benchmark lê `compute_ms` da linha `TIMING`, ou seja, mede só a computação (sem
I/O nem início de processo). Descarta `BENCH_WARMUP` execuções (cache de página, frequência
da CPU) antes de medir, e imprime a máquina usada.

```bash
# Benchmark completo (padrão: 128..4096, 100 gens, 1 aquecimento + 5 runs → CSV em results/sequencial/)
make bench

# Personalizado
make bench BENCH_SIZES="128 256 512 1024" BENCH_GENS=200 BENCH_RUNS=3

# Gráficos a partir do CSV (PNGs em results/sequencial/)
make bench-plot
```

Variáveis de benchmark:
- `BENCH_SIZES`  — tamanhos N×N (padrão: `128 256 512 1024 2048 4096`)
- `BENCH_GENS`   — gerações por execução (padrão: `100`)
- `BENCH_RUNS`   — execuções medidas por tamanho (padrão: `5`)
- `BENCH_WARMUP` — execuções de aquecimento descartadas (padrão: `1`)

Colunas do CSV: `tempo_*_s` são tempos de **computação**; além de média, desvio, mínimo e
máximo há `tempo_mediana_s`, `tempo_total_medio_s` (com I/O) e `mcups_medio`.

## Versão CUDA

`tools/life_cuda.cu` (compila para `bin/life_cuda`). Duas variantes do kernel,
ambas com uma thread por célula e blocos 32×8, fronteira toroidal, dois buffers
no device e redução da população por bloco (shuffle + shared) com `atomicAdd`:
`basic` (leitura direta) e `tiled` (tile 34×10 na memória compartilhada).

```bash
make cuda                      # RTX 2060 Super (sm_75)
make cuda CUDA_ARCH=sm_80      # A100 (NPAD)

./bin/life_cuda <entrada.bin> <saida.bin> <geracoes> [basic|tiled]
LIFE_REDUCE_EVERY=10 ./bin/life_cuda data/soup_4096.bin out.bin 100   # conta população a cada 10 ger.

# Validação contra a sequencial
tests/validate.sh ./bin/life_seq ./bin/life_cuda 100 127 1024 4096
LIFE_VARIANT=tiled tests/validate.sh ./bin/life_seq ./bin/life_cuda 100 127 1024 4096
SIM=./bin/life_cuda tests/run_tests.sh
LIFE_VARIANT=tiled SIM=./bin/life_cuda tests/run_tests.sh
```

O stdout tem só a linha `checksum ...`. Os tempos saem no stderr em uma linha
`TIMING variant=.. w=.. h=.. gens=.. gens_run=.. readbacks=.. read_ms=.. h2d_ms=..
kernel_ms=.. d2h_ms=.. write_ms=.. pop=..`, com `kernel_ms` (cudaEvent) separado das
cópias host↔device da grade e do I/O. O `kernel_ms` inclui a contagem de população
(fundida ao kernel de passo) e as `readbacks` leituras síncronas dela; use
`kernel_ms / gens_run` para o tempo por geração (com extinção antecipada,
`gens_run < gens`). Para validar a variante `tiled` use `LIFE_VARIANT=tiled`.

## Limites

Há três limites diferentes, com origens diferentes. Para os tamanhos do projeto
(até 32768²), nenhum deles é atingido.

| Limite | Valor | Origem | Vale para |
|---|---|---|---|
| Dimensão do `grid.bin` | 1.048.576 (2²⁰) por lado | Constante de software (`GRID_MAX_DIM`) | Todas as versões |
| Altura na versão CUDA | 524.280 linhas | Arquitetura do CUDA (grade de blocos) | Só `life_cuda` |
| Memória | N² bytes por buffer (2 buffers) | Hardware (RAM ou memória da GPU) | Todas as versões |

**1. Dimensão máxima do `grid.bin`: 2²⁰ por lado (todas as versões).**
Definida em `include/grid_io.h` (`GRID_MAX_DIM`) e aplicada em três lugares:
`grid_read` (usado pela `life_seq` e pela `life_cuda`), `gen_soup` e `rle2grid`.
Não depende de hardware nem é exclusiva do gerador: ao alterar o valor e
recompilar tudo, o teto muda para todas as versões. É um limite de *sanidade*, não
técnico: serve para rejeitar na hora um arquivo corrompido ou que não seja um
`grid.bin` (cujos 8 primeiros bytes seriam lidos como dimensões absurdas) e para
garantir que `largura × altura` nunca estoure a aritmética de índices. O código
da sequencial não impõe teto próprio: os índices usam `size_t`.

**2. Altura máxima da versão CUDA: 524.280 linhas.**
O eixo y da grade de blocos aceita no máximo 65.535 blocos, e cada bloco cobre
8 linhas (65.535 × 8). É uma característica da arquitetura CUDA, igual em
qualquer GPU NVIDIA moderna (RTX 2060 Super, A100 etc.), e não do gerador, do
`grid_io` ou da memória da máquina. Acima disso o programa encerra com uma
mensagem de erro e nunca produz saída errada. A largura não tem esse limite. O
limite foi mantido de propósito, porque o projeto vai só até 32768². Se um dia
for preciso suportar alturas maiores, a solução é uma grade 1D linearizada
(`bx = blockIdx.x % nbx`, `by = blockIdx.x / nbx`), que mantém a ordem de
lançamento dos blocos e remove o limite.

**3. Memória (depende da máquina).**
Cada versão guarda dois buffers de N² bytes (1 byte por célula). Na CUDA eles
ficam na memória da GPU; nas versões de CPU, na RAM.

| Grade | 1 buffer | 2 buffers |
|---|---|---|
| 8192² | 64 MiB | 128 MiB |
| 16384² | 256 MiB | 512 MiB |
| 32768² | 1 GiB | 2 GiB |
| 65536² | 4 GiB | 8 GiB |

Por exemplo, uma GPU de 8 GB (RTX 2060 Super) comporta 32768² com folga, mas
não 65536², pois o `cudaMalloc` falha com erro CUDA. Esse é o primeiro limite que
apareceria se alguém tentasse ir além dos tamanhos do projeto, muito antes dos
dois anteriores (2²⁰ × 2²⁰ células seriam 1 TiB por buffer).

## Formato `grid.bin`

Todas as versões leem e escrevem o mesmo formato binário (little-endian):

| offset | tipo                       | conteúdo                                |
| -----: | -------------------------- | --------------------------------------- |
|      0 | `int32_t`                  | largura (N)                             |
|      4 | `int32_t`                  | altura                                  |
|      8 | `uint8_t[altura][largura]` | células: 0 = morta, 1 = viva, row-major |

A linha `r` começa em `8 + r * largura` — use `grid_row_offset(w, r)` como
deslocamento do `MPI_File_read_at`.

## Usando o header comum na sua versão

```c
#include "grid_io.h"

int32_t w, h;
uint8_t *cells;
int err = grid_read("entrada.bin", &w, &h, &cells);      /* valida tudo */
if (err) { fprintf(stderr, "%s\n", grid_strerror(err)); return 1; }
/* ... simula ... */
grid_write("saida.bin", w, h, cells);
printf("checksum %016llx\n", (unsigned long long)grid_checksum(cells, grid_cells(w, h)));
```

Funções úteis para cada versão:

- **MPI**: `grid_partition(h, P, rank, &rows, &row0)` divide as linhas com o
  resto nos primeiros ranks (diferença máxima de 1 linha), e `grid_read_header`
  dá as dimensões antes do `MPI_File_read_at(f, grid_row_offset(w, row0), ...)`.
  Sem MPI-IO dá para ler a faixa direto no buffer com halo:
  `grid_read_rows(path, row0, rows, buf + w)`.
- **Checksum por faixas**: `grid_checksum_update(h, dados, n)` é incremental;
  o resultado só é igual ao do arquivo se as faixas forem processadas na ordem
  das linhas (ex.: rank 0 recebe as faixas na ordem e atualiza).
- **CUDA / C++**: o header tem `extern "C"`; compile `common/grid_io.c` com
  `gcc` e ligue o objeto, ou use `lib/libgridio.a`.

Compilação: `gcc -O3 -fopenmp -Iinclude minha_versao.c common/grid_io.c -o bin/life_xxx`.

## Interface de linha de comando dos simuladores

Para os testes e a validação cruzada funcionarem com qualquer versão, todo
simulador aceita:

```
<simulador> <entrada.bin> <saida.bin> <geracoes>
```

roda exatamente `<geracoes>` gerações e grava a grade final em `<saida.bin>`.
Opções extras (frequência do Allreduce, variante com cópia host/device, etc.)
podem vir **depois** desses três argumentos ou por variável de ambiente.

## Ferramentas

```bash
# sopa aleatória: 4096², 35% vivas, semente 42 (reprodutível em qualquer máquina)
bin/gen_soup -n 4096 -d 0.35 -s 42 -o data/soup_4096.bin
bin/gen_soup -n 1000 -H 600 -o retangular.bin        # largura x altura diferentes

# padrão RLE -> grid.bin (centralizado, ou numa posição dada)
bin/rle2grid -g 256x256 patterns/gosper_glider_gun.rle gun.bin
bin/rle2grid -g 32x32 -p 5,5 patterns/glider.rle glider.bin
bin/rle2grid -m 10 patterns/pulsar.rle pulsar.bin    # tamanho do padrão + margem 10

# checksum / população (formato estável: checksum  LxA  pop=N  arquivo)
bin/gridsum saida.bin
bin/gridsum -s glider.bin                            # desenha em ASCII (até 200x200)

# comparação bit a bit (saída 0 = idênticos, 1 = diferentes, 2 = erro)
bin/gridcmp ref.bin teste.bin
```

**Checksum oficial**: FNV-1a de 64 bits sobre os bytes das células, sem o
cabeçalho. É o que todas as versões devem imprimir para comparação rápida.

**Reprodutibilidade do gerador**: `gen_soup` usa xoshiro256\*\* semeado por
splitmix64 (não depende de `rand()`); cada número de 64 bits gera 2 células
(metade baixa, depois alta) e a célula é viva se o valor de 32 bits for menor
que `floor(d·2^32)`. A grade é gravada linha a linha, então 32768² não exige
1 GiB de RAM.

## Testes e validação

```bash
make test                                         # testa a life_seq + contrato TIMING
tests/run_tests.sh                                # sem SIM: testa o oráculo bin/life_ref
make test-asan                                    # life_seq sob AddressSanitizer + UBSan
SIM="mpirun -np 4 ./bin/life_mpi" tests/run_tests.sh
```

O `run_tests.sh` verifica:

1. ferramentas (I/O, determinismo e densidade do gerador, códigos de saída do gridcmp, erros do rle2grid);
2. **vidas paradas** (block, beehive) não mudam;
3. **osciladores** voltam ao estado inicial após o período (blinker/toad/beacon 2,
   pulsar 3, pentadecathlon 15) e _não_ antes;
4. **glider** desloca (+1,+1) a cada 4 gerações e dá a volta no toro
   (inclusive começando no canto e em grade não quadrada 40×24, que pega
   troca de largura/altura);
5. **Gosper glider gun**: população 36 + 5k na geração 30k;
6. comparação bit a bit com o oráculo em sopas de tamanhos ímpares e não quadrados;
7. **kernel vetorizado**: 180 casos (larguras 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65
   e 100 × alturas 1, 2, 3, 5, 8 × 1 e 4 gerações) idênticos ao oráculo; cobre as bordas, o resto do
   laço vetorizado e as linhas repetidas de h = 1 e h = 2.

A bateria foi conferida com simuladores propositalmente errados (sem
fronteira toroidal; regra B36/S23): ambos são reprovados. O kernel da `life_seq` também foi
submetido a teste de mutação (borda esquerda/direita sem wrap, regra B3/S3, vizinho faltando ou
trocado, colunas não calculadas): todos reprovados. Uma leitura 1 byte além da linha não altera a
saída e só é pega pelo `make test-asan`.

**Validação cruzada** (decisão da 2ª reunião: nenhuma versão está pronta sem
passar no checksum contra a sequencial):

```bash
tests/validate.sh ./bin/life_seq "mpirun -np 4 ./bin/life_mpi" 100 1024 4096
tests/validate.sh ./bin/life_seq ./bin/life_cuda 500 8192
```

## Padrões grandes (demonstração)

```bash
patterns/fetch_large.sh     # baixa o OTCA metapixel da LifeWiki e converte
```

Se o site bloquear o download (403), baixe o RLE pelo navegador em
<https://conwaylife.com/wiki/OTCA_metapixel>, salve como
`patterns/large/otcametapixel.rle` e rode o script de novo.
