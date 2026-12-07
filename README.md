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
tools/run_experiments.py matriz de experimentos (escalabilidade forte/fraca e GPU) -> CSV
tests/test_experiments.sh testes do script de experimentos
tools/plot_experiments.py gráficos (PNG/SVG/PDF) e tabelas Markdown de uma rodada
tests/test_plots.sh    testes do script de gráficos
tools/check_deps.sh    confere os pré-requisitos (make deps)
jobs/npad_*.sbatch     jobs SLURM dos experimentos no NPAD (CPU e GPU)
```

## Pré-requisitos

`make deps` confere tudo abaixo e diz o que falta e como instalar (Ubuntu/Debian). Só o básico é
obrigatório; cada parte opcional afeta apenas os alvos da sua linha.

| Parte | Precisa de | Pacote (Ubuntu) | Alvos |
| --- | --- | --- | --- |
| Básico | `make`, `gcc` (C11), `python3` ≥ 3.8, `timeout` do coreutils GNU | `make gcc python3 coreutils` | `make`, `make test`, `make data`, `make bench` |
| Sanitizers | libasan e libubsan do gcc | `libasan8 libubsan1` | `make test-asan` |
| MPI + OpenMP | `mpicc` e `mpirun` **da mesma** implementação; `taskset` | `openmpi-bin libopenmpi-dev util-linux` | `make mpi`, `make test-mpi`, `make experiments` (strong, weak) |
| CUDA | `nvcc` ≥ 11.0 (sm_80), GPU NVIDIA com driver, compilador host aceito pelo `nvcc` | `nvidia-cuda-toolkit` (ou o toolkit da NVIDIA) | `make cuda`, `make test-cuda`, `make experiments` (gpu) |
| OpenMP em GPU | gcc com offload nvptx **da mesma versão** do gcc usado | `gcc-15-offload-nvptx` (com `OMPGPU_CC=gcc-15` se o `gcc` padrão for outro) | `make omp-gpu`, `make test-omp-gpu`, `make experiments` (gpu) |
| Gráficos | `matplotlib` ≥ 3.5 | `python3-matplotlib`, ou `pip install -r requirements.txt` num `.venv/` | `make plots`, `make test-plots`, `make bench-plot` |

Configuração em que tudo foi desenvolvido e testado (`make deps` nesta máquina):

| Ferramenta | Versão |
| --- | --- |
| Sistema | Windows + WSL2, Ubuntu 26.04 |
| gcc / make / Python | 15.2 / 4.4.1 / 3.14 |
| Open MPI | 4.1.6, compilado em `~/.local/openmpi` (`--disable-mpi-fortran`); use `MPICC=$HOME/.local/openmpi/bin/mpicc` ou ponha o `bin/` dele no `PATH` |
| CUDA | 12.4 (`nvidia-cuda-toolkit`), driver 621.40, RTX 2060 SUPER (sm_75) |
| Offload OpenMP | `gcc-15-offload-nvptx` 15.2 |
| matplotlib | 3.10 (`python3-matplotlib`) |

Observações:

- **WSL2:** o driver da GPU é o do **Windows** (não instale driver NVIDIA dentro do WSL); o
  `nvidia-smi` do WSL já deve listar a GPU. Para `sudo` sem terminal interativo, rode a partir do
  Windows: `wsl -u root -- apt install -y <pacotes>`. O Nsight Compute (`ncu`) precisa que os
  contadores de desempenho sejam liberados no Painel de Controle da NVIDIA, no Windows.
- **`nvcc` e gcc novo:** se o `nvcc` recusar o `g++` padrão, use um mais antigo:
  `make cuda CUDA_CCBIN=g++-13` (`sudo apt install g++-13`).
- **`python3 -m venv` falha** sem o pacote `python3-venv`; o `python3-matplotlib` do sistema
  dispensa o venv (o Makefile usa o `.venv/` se ele existir e o `python3` do sistema se não).
- **NPAD:** compiladores e MPI vêm de `module load`; os módulos testados estão na seção
  [NPAD](#npad-supercomputador-da-ufrn).

## Compilação

```bash
sudo apt install make        # se ainda não tiver
make                         # ferramentas em bin/, biblioteca em lib/libgridio.a
make test                    # testa a life_seq e o contrato TIMING (SIM=... para outra versão)
make test-asan               # idem com AddressSanitizer + UBSan
make cuda && make test-cuda  # versão CUDA e sua suíte (precisa de nvcc e GPU)
make mpi && make test-mpi    # versão MPI + OpenMP e sua suíte (precisa de mpicc/mpirun)
make omp-gpu && make test-omp-gpu   # OpenMP em GPU (precisa de compilador com offload)
make data                    # gera data/soup_{1024,4096,8192,16384}.bin (d=0.35, semente 42)
make data SIZES=32768        # 32768² (1 GiB) se houver disco/memória
make experiments             # matriz de experimentos (ver "Experimentos")
make plots                   # gráficos e tabelas da última rodada (ver "Gráficos e tabelas")
```

## Versão sequencial (baseline oficial de speedup)

A versão sequencial está em `tools/life_seq.c` e compila para `bin/life_seq`. **É o denominador
de todo speedup e eficiência do projeto**, então precisa ser um baseline justo: um único thread,
mas com o kernel escrito para o compilador vetorizar (SIMD dentro de um core). O kernel fica em
`include/life_kernel.h`, e a versão MPI+OpenMP usa a mesma função de linha, de modo que a
comparação entre as duas meça paralelismo e não diferença de kernel. O oráculo `bin/life_ref` continua ingênuo de propósito, só
para conferir corretude.

```bash
make                                                       # compila (inclui life_seq)
./bin/life_seq <entrada.bin> <saida.bin> <geracoes>        # executa
./bin/life_seq data/soup_1024.bin saida.bin 100            # exemplo

make test                                                  # teste do kernel + 46 de corretude + contrato TIMING
make test-asan                                             # life_seq sob ASan + UBSan (caminho escalar)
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

Medido numa VM compartilhada de 1 vCPU (Xeon 2,3 GHz, SSE2/AVX2 disponíveis) cujo L3 reportado é
de 504 MiB: **até N=4096 tudo cabe em cache**, então os números absolutos são otimistas frente a um
nó em que a grade vem da DRAM. **A tabela é uma rodada e varia entre rodadas**: numa repetição o
ganho em N=4096 foi 39x (contra 23x acima), porque o baseline anterior oscila bastante. O que é
estável é a ordem de grandeza (de ~13x a ~39x, em todos os tamanhos) e os checksums idênticos.
Refaça a tabela no ambiente de execução, com mais repetições, antes de usá-la nos slides.

**Como reproduzir a tabela.** O `make bench` mede só o `bin/life_seq` atual, com o mesmo número de
gerações para todos os tamanhos, então não gera as colunas "anterior" nem `-march=native`. Para
comparar binários use `tools/bench_variants.py`, que mantém o trabalho por tamanho ≈ constante
(`gerações = trabalho / N²`), descarta 1 aquecimento, reporta a mediana e **aborta se os checksums
diferirem** entre os binários:

```bash
# "anterior" = life_seq.c do último commit antes do PR 1b (git log --oneline -- tools/life_seq.c)
git show <commit-anterior>:tools/life_seq.c > /tmp/life_seq_anterior.c
gcc -O3 -std=c11 -Iinclude /tmp/life_seq_anterior.c common/grid_io.c -o /tmp/life_seq_anterior
gcc -O3 -march=native -std=c11 -Iinclude tools/life_seq.c common/grid_io.c -o /tmp/life_seq_native
python3 tools/bench_variants.py -s 256,1024,2048,4096 \
    anterior=/tmp/life_seq_anterior novo=bin/life_seq native=/tmp/life_seq_native
```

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
make test-timing SIM="./bin/life_cuda"        # CUDA (make cuda antes)
SIM="mpirun -np 4 ./bin/life_mpi_omp" tests/test_timing.sh   # MPI (make mpi antes)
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

## Versão MPI + OpenMP

`tools/life_mpi_omp.c` (compila para `bin/life_mpi_omp` com `make mpi`, fora do `make` padrão).
O lançador (`mpirun`/`mpiexec`) precisa ser da mesma implementação de MPI do `mpicc` usado no
build. A suíte usa por padrão `mpirun --oversubscribe --bind-to none` (flags do Open MPI); com
outra implementação, passe `MPIRUN`. Ela também precisa do `timeout` do coreutils (com `-k`), que
transforma um deadlock na troca de halo em falha em vez de travar a suíte.
Usa o **mesmo kernel da sequencial** (`life_row` de `include/life_kernel.h`) e as mesmas flags
(`-O3`, `OPT`), mais `-fopenmp`.

```bash
make mpi                                         # mpicc do PATH
make mpi MPICC=$HOME/.local/openmpi/bin/mpicc    # outro wrapper
make test-mpi                                    # suíte da versão MPI (~1,5 min), Open MPI
MPIRUN=mpiexec make test-mpi                     # MPICH e outros (sem --oversubscribe)

OMP_NUM_THREADS=3 mpirun -np 2 ./bin/life_mpi_omp <entrada.bin> <saida.bin> <geracoes>
LIFE_HALO=sendrecv mpirun -np 4 ./bin/life_mpi_omp data/soup_4096.bin out.bin 100
```

**Design**

- **Decomposição 1D por faixas de linhas** (`grid_partition`: o resto vai para os primeiros
  ranks). Exige altura ≥ P; com menos linhas que processos, o programa sai com erro claro.
- **Halo em anel:** cada rank guarda 2 linhas fantasma e troca com os vizinhos de cima e de
  baixo a cada geração; o último rank é vizinho do primeiro (fronteira toroidal).
  `LIFE_HALO=overlap` (padrão) posta `MPI_Isend/Irecv`, calcula o miolo da faixa (que não
  depende do halo) enquanto ele chega, espera e calcula a 1ª e a última linha.
  `LIFE_HALO=sendrecv` faz a troca bloqueante e depois calcula tudo.
- **OpenMP:** `parallel for schedule(static)` sobre as linhas locais; `MPI_Init_thread` em modo
  `FUNNELED` (só a thread mestre chama MPI, fora das regiões paralelas); buffers inicializados em
  paralelo com o mesmo escalonamento (first touch, para o NUMA).
- **I/O:** o rank 0 lê e distribui (`MPI_Scatterv`), e no fim reúne (`MPI_Gatherv`) e grava.
  As contagens são em linhas (tipo derivado de `w` bytes), para não estourar o `int` do MPI.
  O rank 0 libera a grade inteira durante o laço. MPI-IO fica como melhoria futura.
- **Passo BSP global:** população por `MPI_Allreduce` na última geração e, com
  `LIFE_REDUCE_EVERY=K`, a cada K gerações, parando se ela zerar (como na CUDA).

**Medição.** Contrato `TIMING` com `version=mpi_omp`, `procs=P` e `threads=T`, impresso só pelo
rank 0. `threads` é o tamanho **real** da equipe OpenMP (pode ser menor que `OMP_NUM_THREADS`, por
exemplo com `OMP_THREAD_LIMIT`), o menor entre os ranks; se variar entre eles, o maior vai no extra
`threads_max`. `total_ms` usa o relógio do host e vai de antes do `MPI_Init_thread` até depois do
`MPI_Finalize`. Argumentos e variáveis de ambiente valem os do rank 0, transmitidos aos outros por
`MPI_Bcast`, para que os ranks nunca divirjam sobre gerações, K ou modo de halo. `MPI_Barrier` antes de iniciar o cronômetro; `compute_ms` é o **máximo** entre os ranks.
Extras: `comm_ms` (tempo de troca de halo + `Allreduce`, máximo entre os ranks), `halo`,
`reduce_every`, `reductions` e `pop`. No modo `overlap`, `comm_ms` conta só a parte não escondida
atrás do cálculo (postar + esperar). Em qualquer modo ele inclui a **espera pelo vizinho mais
lento**, então mede sincronização além de transferência.

**Resultados locais** (Ryzen 5 5500, 6 núcleos/12 threads, 1 nó NUMA, WSL2; Open MPI 4.1.6;
mediana de 5 após 1 aquecimento; `--map-by slot:PE=T --bind-to core`,
`OMP_PLACES=cores OMP_PROC_BIND=close`; checksum igual ao da sequencial em todas as execuções):

| P×T | 4096², 200 ger.: speedup (overlap / sendrecv) | 1024², 2000 ger.: speedup (overlap / sendrecv) |
|---|---:|---:|
| 1×1 | 0,97 / 0,97 | 1,00 / 0,99 |
| 1×2 | 1,35 / 1,40 | 1,71 / 1,82 |
| 2×1 | 1,34 / 1,34 | 1,73 / 1,79 |
| 1×3 | 1,59 / 1,59 | 2,35 / 2,36 |
| 3×1 | 1,56 / 1,54 | 2,27 / 2,22 |
| 1×6 | 1,78 / 1,73 | 2,79 / 2,95 |
| 2×3 | 1,67 / 1,62 | 2,88 / 2,96 |
| 3×2 | 1,74 / 1,70 | 2,65 / 2,81 |
| 6×1 | 1,69 / 1,75 | 2,78 / 2,81 |

Leitura (máquina local; os resultados do NPAD, com 128 núcleos, estão na seção 11 do
`ACHADOS_HPC.md`):

- **Satura cedo:** com 6 núcleos o speedup fica em ~1,75× (4096²) e ~2,9× (1024²). A sequencial
  vetorizada já processa ~5,9 bilhões de células/s em 4096² (~18 GB/s de tráfego, com as duas
  grades de 32 MiB fora do L3 de 16 MB), então a hipótese é limite de banda de memória; em 1024²
  (2 MiB, cabe no L3) escala melhor, mas também satura, possivelmente por queda do clock de boost
  com todos os núcleos ativos e pela banda do L3. Ainda não medido com contadores de hardware.
- **MPI × OpenMP:** com o mesmo P×T, as combinações ficam próximas; `comm_ms` cresce com P
  (6×1 em 4096²: ~55-65 ms de ~330 ms) e é ~2 ms com P = 1.
- **overlap × sendrecv:** numa máquina só (memória compartilhada) a troca de uma linha é barata e
  a diferença fica dentro do ruído. O ganho da sobreposição deve aparecer com vários nós no NPAD.
- Em 8192² (100 ger.) a sequencial ficou 15-25% mais lenta que o MPI 1×1 com o mesmo kernel, de
  forma repetida, mas com ruído de ±15% entre execuções no WSL; pré-tocar o buffer de saída ou
  imitar o layout do MPI não explicou a diferença com clareza. A conferir no NPAD antes de usar
  esses números.

No NPAD: Open MPI 4.1.8 (`libraries/openmpi/4.1.8-gnu8`); ver a seção
[NPAD](#npad-supercomputador-da-ufrn).

## Versão OpenMP em GPU

`tools/life_omp_gpu.c` (compila para `bin/life_omp_gpu` com `make omp-gpu`, fora do `make` padrão).
Offload com diretivas `target` do OpenMP; o compilador fica em `OMPGPU_CC`/`OMPGPU_FLAGS`.

Escolha **um** compilador. O pacote de offload precisa ser da **mesma versão** do gcc que compila:
`gcc-15-offload-nvptx` só serve ao `gcc-15`. Se o `gcc` do sistema for de outra versão, passe
`OMPGPU_CC=gcc-15` (ou instale o pacote `gcc-NN-offload-nvptx` da versão do seu `gcc`).

```bash
# (a) gcc com offload para NVIDIA — configuração testada: gcc 15.2 + gcc-15-offload-nvptx (Ubuntu)
sudo apt install gcc-15-offload-nvptx
make test-omp-gpu OMPGPU_CC=gcc-15                 # compila e testa

# (b) NVIDIA HPC SDK — alternativa, não testada aqui
make test-omp-gpu OMPGPU_CC=nvc OMPGPU_FLAGS="-O3 -mp=gpu -gpu=cc75,cc80"

OMP_TARGET_OFFLOAD=MANDATORY ./bin/life_omp_gpu <entrada.bin> <saida.bin> <geracoes>
```

**Ao trocar de compilador ou de flags, apague o binário antes** (`rm -f bin/life_omp_gpu`): o `make`
não rastreia `OMPGPU_CC`/`OMPGPU_FLAGS` e reaproveitaria o executável anterior, e os testes
passariam sem nunca usar o compilador novo. Passe as variáveis no mesmo `make test-omp-gpu` que
compila e testa, como acima.

Com o gcc do Ubuntu as flags padrão incluem `-fno-stack-protector -fcf-protection=none`: o Ubuntu
liga essas proteções por padrão, e o código gerado para a GPU não as suporta
(`__stack_chk_guard` não existe no dispositivo). Elas precisam valer no binário todo, porque o
código da GPU sai da mesma compilação do host (LTO).

**Design**

- **Dados residentes na GPU:** os dois buffers são alocados com `omp_target_alloc` e ficam no
  dispositivo durante todas as gerações (troca de ponteiros no host, `is_device_ptr` nas regiões).
  A grade só atravessa o barramento na ida (`h2d_ms`) e na volta (`d2h_ms`), com `omp_target_memcpy`.
  Com 0 gerações nada vai para a GPU (a saída é a entrada): `h2d_ms`, `compute_ms` e `d2h_ms`
  ficam 0, e uma grade que cabe na RAM mas não cabe duas vezes na GPU ainda pode ser regravada.
  A verificação de offload continua valendo nesse caso.
- **Kernel:** `target teams distribute parallel for` sobre as linhas e `simd` sobre as colunas.
  No gcc/nvptx, `parallel` vira warps e `simd` vira as 32 lanes de cada warp, então cada warp
  percorre uma linha com acessos coalescidos. A população, quando pedida, é somada na mesma passada
  com `reduction(+:pop)`. `LIFE_REDUCE_EVERY` e a parada na extinção funcionam como na CUDA.
- **Sem fallback silencioso:** o programa confere que existe dispositivo
  (`omp_get_num_devices`) e que a região `target` roda nele (`omp_is_initial_device()` falso lá
  dentro); senão aborta (exit 1) em vez de medir a CPU como se fosse a GPU. Rode com
  `OMP_TARGET_OFFLOAD=MANDATORY` para o runtime também recusar. A suíte testa a recusa com
  `OMP_TARGET_OFFLOAD=DISABLED`.
- **Medição:** relógio do host; as regiões `target` não usam `nowait`, então terminam com a GPU
  sincronizada. As duas versões do kernel (com e sem contagem) rodam uma vez antes do cronômetro,
  porque a 1ª região paga a carga do módulo. `TIMING` com `version=omp_gpu` e os extras `device`,
  `devices`, `offload=gpu`, `reduce_every`, `readbacks` e `pop`.

**Mapeamento do laço** (RTX 2060 SUPER, gcc 15.2, 4096², 100 ger., `compute_ms`):

| Diretivas | ms |
|---|---:|
| `teams distribute parallel for collapse(2)` sobre (i, j) | 900 |
| idem + `simd` | 875 |
| linhas: `teams distribute parallel for`; colunas: `simd` | 155 |
| idem + `thread_limit(256)` (**adotado**) | 141 |
| idem + `num_teams(136)` ou `num_teams(1024)` | 150 / 350 |

Com `collapse(2)`, cada iteração recupera `i` e `j` com divisão de 64 bits, e sem `simd` cada warp
usa só uma lane. Aumentar `num_teams` piorou: o gcc continua lançando 1 *team* por SM (34) e emula
os extras com laços.

**OpenMP-GPU × CUDA × sequencial** (mesma máquina, 100 gerações, mediana de 3 após 1 aquecimento;
checksum igual ao da sequencial em todas):

| N | seq (ms) | CUDA basic (ms) | OpenMP-GPU (ms) | OpenMP-GPU / CUDA | h2d + d2h OpenMP-GPU (ms) |
|---|---:|---:|---:|---:|---:|
| 1024 | 13,6 | 2,4 | 100,5 | 42× | 0,3 |
| 4096 | 257 | 41 | 142 | 3,5× | 4,4 |
| 8192 | 1292 | 137 | 289 | 2,1× | 17,5 |
| 16384 | 4148 | 547 | 781 | 1,4× | 75,5 |

- **Custo fixo por geração de ~1 ms** no OpenMP-GPU do gcc (a CUDA lança um kernel em ~0,02 ms):
  em 1024² ele é quase todo o tempo, e o OpenMP-GPU perde até da sequencial; a diferença para a
  CUDA cai conforme a grade cresce e o custo fixo se dilui. Uma região `target` vazia custa
  ~0,17 ms nessa máquina; o resto é provavelmente a inicialização das equipes no runtime nvptx do
  gcc (hipótese, sem profiler: o `nsys` deste ambiente não gera relatório e os contadores da GPU
  estão bloqueados no WSL).
- **Transferências:** `h2d`/`d2h` iguais às da CUDA (mesmo barramento, mesma quantidade de bytes).
- Esse custo fixo é do runtime do compilador, não do OpenMP em si: outro compilador (por exemplo o
  `nvc` do NVIDIA HPC SDK) pode ter um custo bem diferente.
- **A mesma diretiva rende muito diferente em cada compilador**, por isso o `step` tem duas formas
  (`#ifdef __NVCOMPILER`). Medido em 07/12 (100 gerações, mediana de `compute_ms`):

  | Diretiva | gcc-15, RTX 2060 SUPER, 8192² | `nvc` 24.11, A100, 8192² |
  | --- | ---: | ---: |
  | linhas em `teams distribute parallel for`, colunas em `simd` (forma do gcc) | **286 ms** | 1206 ms (mais lento que a sequencial) |
  | `teams distribute parallel for collapse(2)` | 3277 ms | 95 ms |
  | `teams loop collapse(2)` (forma do `nvc`) | — | **70 ms** (17× a sequencial; CUDA basic: 41 ms) |

  O gcc espalha o `simd` interno pelas 32 threads de um warp; o `nvc` deixa cada thread com uma
  linha inteira, a menos que os dois laços sejam juntados. Portabilidade de código não é
  portabilidade de desempenho.

## Versão CUDA

`tools/life_cuda.cu` (compila para `bin/life_cuda`). Duas variantes do kernel,
ambas com uma thread por célula e blocos 32×8, fronteira toroidal, dois buffers
no device e redução da população por bloco (shuffle + shared) com `atomicAdd`:
`basic` (leitura direta da memória global) e `tiled` (tile 34×10 na memória compartilhada).

```bash
make cuda                       # SASS sm_75 (RTX 2060 Super) + sm_80 (A100) + PTX compute_80
make cuda CUDA_ARCH=native      # só a GPU desta máquina (CUDA 11.6 ou mais novo)
make cuda CUDA_ARCH=sm_75       # só Turing (CUDA 10.x, sem suporte a sm_80)
make cuda CUDA_CCBIN=g++-13     # compilador host compatível com a versão do nvcc
make test-cuda                  # suíte da CUDA (basic e tiled)

./bin/life_cuda <entrada.bin> <saida.bin> <geracoes> [basic|tiled]
LIFE_REDUCE_EVERY=10 ./bin/life_cuda data/soup_4096.bin out.bin 100   # conta população a cada 10 ger.

# Validação contra a sequencial
tests/validate.sh ./bin/life_seq ./bin/life_cuda 100 127 1024 4096
LIFE_VARIANT=tiled tests/validate.sh ./bin/life_seq ./bin/life_cuda 100 127 1024 4096
```

O binário padrão traz código nativo para Turing (sm_75) e Ampere (sm_80), então o mesmo
`bin/life_cuda` roda na máquina local e no NPAD; em GPUs mais novas o PTX é compilado
por JIT na primeira execução (fora do cronômetro, ver abaixo). Esse padrão precisa do
**CUDA 11.0 ou mais novo** (primeira versão com `sm_80`). Com um toolkit mais antigo, use
`CUDA_ARCH=sm_75`. O `make` não rastreia
mudança de flags: apague `bin/life_cuda` antes de recompilar com outra `CUDA_ARCH`.
O nvcc só aceita compiladores host até uma certa versão (o CUDA 12.4 suporta até o
gcc 13); se o `g++` padrão for mais novo, use `CUDA_CCBIN`.

No NPAD: CUDA 12.6 com o gcc 8.5 do sistema como compilador host; ver a seção
[NPAD](#npad-supercomputador-da-ufrn).

**Medição.** A CUDA segue o contrato `TIMING` (ver acima) com `version=cuda_basic` ou
`version=cuda_tiled`, `procs=1`, `threads=1`, e os extras `variant`, `gpu` (nome, com `_`
no lugar de espaços), `cc` (compute capability), `reduce_every`, `readbacks` e `pop`:

```
TIMING version=cuda_basic w=4096 h=4096 gens=500 gens_run=500 procs=1 threads=1 read_ms=..
       h2d_ms=.. compute_ms=.. d2h_ms=.. write_ms=.. total_ms=.. variant=basic
       gpu=NVIDIA_GeForce_RTX_2060_SUPER cc=7.5 reduce_every=0 readbacks=1 pop=..
```

- `compute_ms` (cudaEvent, com a GPU sincronizada) é só o laço de gerações. Inclui a
  contagem de população (fundida ao kernel de passo) e as `readbacks` leituras síncronas
  dela: 1 na última geração, mais uma a cada K com `LIFE_REDUCE_EVERY=K`. Para isolar o
  custo da redução, compare `K=0` com `K=1`. Com extinção antecipada `gens_run < gens`;
  o MCUPS do `timing_lib` já usa `gens_run`.
- `h2d_ms` e `d2h_ms` são as cópias da grade, fora de `compute_ms`.
- **Aquecimento:** antes do cronômetro rodam as duas instanciações do kernel escolhido (com e
  sem contagem), o memset e a leitura do contador. Com o carregamento preguiçoso de módulos do
  CUDA 12 (e o JIT de PTX em GPUs sem SASS no binário), a 1ª chamada de cada kernel é cara;
  antes só a instanciação sem contagem era aquecida, e a com contagem caía dentro do tempo.
- A altura é conferida pelo cabeçalho (`grid_read_header`) antes de ler a grade, então uma
  entrada acima do limite (ver "Limites") é recusada sem pagar a leitura.

**basic × tiled** (RTX 2060 SUPER, sopa d=0,35, 500 gerações, mediana de 5 após 1 aquecimento,
`compute_ms`):

| N | basic (ms) | tiled antes (ms) | tiled agora (ms) | tiled/basic |
|---|---:|---:|---:|---:|
| 4096 | 177 | 322 | 291 | 1,64× |
| 8192 | 730 | 1272 | 1205 | 1,65× |
| 16384 | 2990 | 5261 | 4847 | 1,62× |

A carga do tile foi simplificada: o módulo pela largura e pela altura agora só acontece nas
bordas da grade, e isso deu 5 a 10% de ganho. Outras duas formas de carregar o tile foram
medidas e ficaram mais lentas. Uma era cada thread carregar a sua célula e as threads de borda
carregarem o halo (+18 a 25%). A outra era um laço 2D (+30%). Nas duas, só algumas lanes e
alguns warps fazem o trabalho extra, e esse desvio custa mais que a divisão.

Mesmo assim a `tiled` perde da `basic`. A explicação provável, **ainda não confirmada com
profiler**, é que o cache L1 da GPU já aproveita o reuso dos 8 vizinhos, que é justamente o que
o tile tentaria explorar. No WSL os contadores de desempenho da GPU não ficam acessíveis
(`ERR_NVGPUCTRPERM`); para confirmar, rode o Nsight Compute no NPAD e compare a taxa de acerto
no L1 (`l1tex__t_sector_hit_rate.pct`) e as paradas em barreira das duas variantes. Além disso, a `tiled` ainda
paga a barreira (`__syncthreads`), carrega 33% de células extras (o halo) e faz uma 2ª passada
de carga com só 84 das 256 threads ativas. As duas variantes continuam
disponíveis para os experimentos. Esses números são da máquina local; na A100 a `tiled` também
perde (1,4×), ver a seção 11.6 do `ACHADOS_HPC.md`.

## Experimentos

`tools/run_experiments.py` roda a matriz inteira com um comando e grava os resultados em
`results/experimentos/<data>_<máquina>_<perfil>/`. É de lá que saem os números dos slides.

```bash
make && make mpi && make cuda && make omp-gpu OMPGPU_CC=gcc-15
make experiments EXP_PROFILE=slides                # a rodada dos slides (strong + weak + gpu)
make experiments                                   # perfil completa: a matriz inteira
make experiments EXP_PROFILE=rapida                # minutos, para conferir uma mudança
make experiments EXP_PROFILE=teste                 # segundos, para testar o script
make experiments EXP_ARGS="--suite strong weak"    # só CPU
make experiments EXP_ARGS="--suite gpu --versions cuda_tiled omp_gpu --gpu-sizes 4096 16384"
make experiments EXP_ARGS="--dry-run"              # só lista as configurações, sem rodar
python3 tools/run_experiments.py --help            # todas as opções
```

### Perfis de rodada

Cada perfil é um conjunto de padrões para um propósito; qualquer opção passada em `EXP_ARGS`
vale por cima dele (ex.: `EXP_PROFILE=rapida EXP_ARGS="--suite gpu"`).

| Perfil | Para quê | O que muda em relação à `completa` | Configurações | Tempo aqui¹ |
| --- | --- | --- | ---: | --- |
| `teste` (= `--quick`) | testar o script e a cadeia até os gráficos (`make test-experiments`) | N = 256/512, 10 gerações, núcleos 1/2/4, 2 medidas | 24 | ~10 s |
| `rapida` | conferir uma mudança de código ou ensaiar a apresentação; **sem baseline** nas gerações grandes | strong 4096 e 8192; weak 4096 colunas × 1024 linhas por núcleo; GPU até 8192², sequencial só em 100 gerações; 3 medidas | 82 | ~3,5 min (medido) |
| **`slides`** | **a rodada da apresentação** (padrão dos `jobs/*.sbatch` do NPAD) | strong só 4096² e 16384²; GPU com 10 e 100 gerações (sem 1000), **sequencial em todos os tamanhos**, até 32768² | 90 | ~14 min (estimado³) |
| `completa` (padrão do script) | a matriz inteira, **sem cortes**: para quando o time precisar dos pontos que o `slides` deixa de fora | — (matriz da tabela abaixo, com a sequencial da GPU em **todos** os tamanhos e gerações, inclusive 32768² × 1000) | 131 | ~55 min (estimado²) |

¹ Ryzen 5 5500 (6 núcleos) e RTX 2060 SUPER, no WSL2.
² A matriz anterior, com a sequencial da GPU só em 100 gerações (119 configurações), levou 34 min
medidos; a sequencial em 10 e 1000 gerações acrescenta ~20 min, quase todos em 32768² × 1000
(~2,6 min por execução × 6). Não foi rodada inteira aqui.
³ A mesma rodada medida de 34 min, sem o que o `slides` corta.

**Por que o `slides` corta o que corta.** Os cortes tiram pontos que custam caro e não mudam
nenhuma conclusão da apresentação; o `completa` continua disponível sem eles.

- **Strong sem 8192²:** 4096² com 128 núcleos deixa só 32 linhas por rank e mostra a
  comunicação dominando; 16384² mostra o caso que escala. 8192² fica no meio dos dois.
- **GPU sem 1000 gerações:** o `compute_ms` não inclui as transferências, então com 100
  gerações o speedup já está em regime; 10 gerações mostram o regime em que o custo fixo pesa.
  As 1000 gerações só multiplicam os tempos por 10, e a sequencial em 32768² × 1000 (baseline e
  referência do checksum) sozinha leva ~20 min.
- **Mantidos:** a sequencial em todos os tamanhos da GPU, todas as divisões P×T, os dois modos de
  halo, o weak inteiro e 5 medidas por configuração.

O perfil entra no nome da pasta. `make plots` sem `PLOT_RUN` usa a rodada mais recente que não
seja do perfil `teste`.

| Suíte | O que varia | Padrão |
| --- | --- | --- |
| `strong` | todas as divisões P×T de cada contagem de núcleos (1×4, 2×2, 4×1 ...), N fixo; halo `overlap` e `sendrecv` com P > 1; sequencial como baseline | N = 4096, 8192, 16384; 100 gerações; núcleos 1, 2, 4, ... até os núcleos **físicos** |
| `weak` | altura = linhas por núcleo × P×T (trabalho por núcleo constante); MPI puro (c×1) e OpenMP puro (1×c) | largura 8192, 2048 linhas por núcleo, 100 gerações |
| `gpu` | N e gerações; `cuda_basic`, `cuda_tiled`, `omp_gpu`; sequencial (baseline) em todos os N e gerações (`--gpu-seq-gens` restringe) | N = 1024 ... 32768; 10, 100 e 1000 gerações |

Todas as configurações usam a mesma sopa (densidade 0,35, semente 42; gerada se faltar),
1 execução de aquecimento descartada e 5 medidas (`--warmup`, `--runs`). Regras aplicadas a
**cada** execução:

- **Checksum igual ao da sequencial** na mesma entrada e no mesmo número de gerações. A
  referência é rodada uma vez com a `life_seq` e guardada em `results/experimentos/ref_checksums.json`
  (chave: sha256 da entrada + gerações). Execução que não bate fica no `raw.csv` com
  `checksum_ok=0`, sai do resumo e o script termina com código 1.
- **TIMING conferido contra o pedido**: `version`, `w`, `h`, `gens`, `procs`, `threads` (e o
  `halo` no MPI) têm de ser os pedidos. Um `mpirun` que subiu menos ranks, ou um binário
  trocado, vira erro em vez de número errado.
- **Ambiente fixo**: as variáveis `LIFE_*` e `OMP_*` herdadas são descartadas; o script define
  `OMP_NUM_THREADS`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores` e, no OpenMP-GPU,
  `OMP_TARGET_OFFLOAD=MANDATORY`. Cada rank MPI fica preso a T núcleos (`--mpi-launch`, padrão
  `mpirun -np {procs} --map-by slot:PE={threads} --bind-to core`; no SLURM,
  `srun -n {procs} -c {threads} --cpu-bind=cores`); as versões de um processo só ficam presas ao
  primeiro núcleo disponível (`taskset`). A saída dos simuladores vai para `/dev/null`.

Arquivos gerados:

- `raw.csv`: uma linha por execução medida, com `suite, version, halo, w, h, gens, gens_run,
  procs, threads, rep`, os seis tempos do contrato, `comm_ms`, `mcups`, `checksum`,
  `checksum_ref` e `checksum_ok`. É gravado a cada execução, então um job interrompido não perde
  o que já rodou.
- `summary.csv`: uma linha por configuração, só com as execuções válidas: mediana, desvio e
  mínimo de `compute_ms`, medianas dos outros tempos, de `comm_ms` e de MCUPS. Speedup e
  eficiência são calculados a partir dele (PR 6), sobre a linha `version=seq` da mesma suíte.
- `meta.json`: máquina, CPU, núcleos físicos e lógicos permitidos, memória, GPU, driver,
  `nvcc`, `gcc`, `mpicc --showme`, `mpirun --version`, o lançador MPI, os comandos de
  compilação (`make -n -B`), o hash do commit (e se havia mudanças não commitadas), as entradas
  com sha256 e os argumentos usados.
- `log.txt`: cada configuração, na ordem, com o comando exato da primeira medida.

**Escolha de núcleos.** `--cores` limita-se aos núcleos físicos do cpuset (hyperthreads
dividem as unidades de execução e distorcem a escalabilidade); passar mais do que isso gera um
aviso, porque o resultado não serve para os slides. Para medir só algumas contagens:
`--cores 1 2 4 8`.

**No NPAD**: `sbatch jobs/npad_cpu.sbatch` e `sbatch jobs/npad_gpu.sbatch`; ver a seção
[NPAD](#npad-supercomputador-da-ufrn).

Custo: ver a tabela de perfis acima. Na CPU do NPAD (128 núcleos) a suíte `strong` tem mais
divisões P×T: são 146 configurações de CPU no `slides` e 211 no `completa` (`--dry-run` mostra a
lista).

## NPAD (supercomputador da UFRN)

**Dados de acesso não ficam no repositório** (ele é público): usuário, servidor, porta e conta
SLURM vêm do e-mail de criação da conta de cada um. Sugestão: uma entrada `Host npad` no
`~/.ssh/config` da sua máquina (com `HostName`, `Port` e `User`) e, no `~/.bashrc` do NPAD,
`export SBATCH_ACCOUNT=<conta>` (o SLURM usa essa variável como `--account` dos jobs). A QOS da
conta pode ser preemptível (um job pode ser interrompido por outro de prioridade maior); o
`raw.csv` é gravado a cada execução, então o que já rodou fica.

| Partição | Nó | Uso aqui |
| --- | --- | --- |
| `amd-512` | 2 × AMD de 64 núcleos (128 físicos, 256 com SMT), 512 GB | `jobs/npad_cpu.sbatch` (strong, weak), nó exclusivo |
| `gpu-4-a100` | 4 × A100 (sm_80), 2 × 64 núcleos | `jobs/npad_gpu.sbatch` (padrão), 1 GPU; jobs podem ser cancelados após 6 h |
| `gpu-8-v100` | 8 × V100 (sm_70), 2 × 16 núcleos | alternativa: `sbatch --partition=gpu-8-v100 jobs/npad_gpu.sbatch` |

Módulos e comandos de compilação testados no nó de login (07/12/2026):

| Versão | Módulos | Compilação |
| --- | --- | --- |
| base, sequencial | `compilers/gnu/14.2.0` | `make` (`make test` passa) |
| MPI + OpenMP | `+ libraries/openmpi/4.1.8-gnu8` | `make mpi` |
| CUDA | `compilers/gnu/14.2.0 compilers/nvidia/cuda/12.6` | `make cuda CUDA_ARCH=sm_80 CUDA_CCBIN=/usr/bin/g++` |
| OpenMP em GPU | `compilers/nvidia/nvhpc/24.11` | `make omp-gpu OMPGPU_CC=nvc OMPGPU_FLAGS="-O3 -mp=gpu -gpu=cc80,cuda12.6"` |
| scripts | `softwares/python/3.13.7-gnu8` | o `python3` do sistema é o 3.6, velho demais |

Armadilhas encontradas:

- **`module` só em shell de login:** os jobs começam com `#!/bin/bash -l`; por `ssh` não
  interativo, use `ssh ... 'bash -l -c "..."'`.
- **Open MPI 5.0.10** (`libraries/openmpi/5.0.10-gnu14-ucxmt`) não linka no nó de login
  (`xpmem_make` indefinido); o 4.1.8 é da mesma série usada no desenvolvimento.
- **`nvcc` 12.6 recusa gcc > 13**: o gcc 8.5 do sistema (`/usr/bin/g++`) serve de host.
- **O gcc 14.2 do NPAD não tem offload para GPU**; o OpenMP-GPU usa o `nvc`. Sem GPU (nó de
  login), o `nvc` não acha o driver e exige a versão do CUDA explícita (`-gpu=...,cuda12.6`).
- **`CUDA_ARCH`:** o binário padrão cobre sm_75 e sm_80 (+ PTX); a V100 é sm_70. O job de GPU
  compila no próprio nó para a compute capability da GPU alocada (`nvidia-smi`).
- **Sem `git` nos nós de computação:** cada job copia o código (sem `results/`, `data/` e
  `.git`) para `.work/<job>/` e compila lá; assim jobs simultâneos não apagam o `bin/` um do
  outro. O commit vai para o `meta.json` lido de `.git`; se havia mudanças não commitadas fica
  "desconhecido" (os gráficos mostram `commit abc1234?`).
- **matplotlib** não está instalado: os gráficos são feitos na máquina local, depois de copiar a
  rodada.

Rodar:

```bash
ssh npad                                                       # ver ~/.ssh/config acima
echo 'export SBATCH_ACCOUNT=<conta>' >> ~/.bashrc && source ~/.bashrc   # uma vez
git clone https://github.com/joaoMiguelSousaOliveira/jogo_da_vida_CAD.git && cd jogo_da_vida_CAD
sbatch --export=ALL,EXP_PROFILE=teste jobs/npad_cpu.sbatch     # ensaio: minutos
sbatch --export=ALL,EXP_PROFILE=teste jobs/npad_gpu.sbatch
squeue -u $USER                                                # acompanhar
sbatch jobs/npad_cpu.sbatch                                     # perfil slides (apresentação)
sbatch jobs/npad_gpu.sbatch
sbatch --export=ALL,EXP_PROFILE=completa jobs/npad_cpu.sbatch  # matriz inteira, se precisar
sbatch --nodes=2 jobs/npad_cpu.sbatch                          # perfil slides em 2 nós
```

O job de CPU começa registrando no log onde o `mpirun` prende cada rank (`--report-bindings`,
em P×T = 128×1, 16×8 e 2×64), como evidência de que não há dois ranks no mesmo núcleo.

**Vários nós.** Com `sbatch --nodes=K`, o job passa `--nodes K` ao `run_experiments.py`:
- toda configuração usa os K nós: P é múltiplo de K e os ranks se dividem igualmente
  (`--map-by ppr:{ppn}:node:PE={threads}`, com `{ppn}` = P / K), pela InfiniBand;
- os núcleos vão até K × 128; a série "OpenMP puro" vira "1 rank por nó" (K × c/K), e a
  eficiência fraca usa a sequencial como T(1), porque não há 1×1;
- o log registra o binding e quantos ranks ficaram em cada nó;
- a rodada sai em `results/experimentos/<data>_<nó>_<perfil>_Knos/`.

Para comparar com a rodada de 1 nó (mesmo número de núcleos, melhor divisão P×T em cada uma):
`make plots PLOT_RUN=<rodada de 2 nós> PLOT_ARGS="--um-no <rodada de 1 nó>"` gera `strong_nos`.

A saída de cada job fica em `life-cpu-<job>.out` / `life-gpu-<job>.out` e a rodada em
`results/experimentos/<data>_<nó>_<perfil>/`. Para os gráficos, na máquina local:

```bash
scp -r npad:jogo_da_vida_CAD/results/experimentos/<rodada> results/experimentos/
make plots PLOT_RUN=results/experimentos/<rodada>
```

As rodadas de CPU e de GPU saem em pastas separadas (jobs diferentes); `make plots` em cada uma
gera as figuras da sua suíte.

## Gráficos e tabelas

`tools/plot_experiments.py` lê uma rodada de `results/experimentos/` (só execuções com
`checksum_ok=1`) e grava figuras e tabelas em `<rodada>/figuras/`. Mediana e desvio são
recalculados do `raw.csv`.

```bash
make plots                                                   # rodada mais recente (fora do perfil teste)
make plots PLOT_RUN=results/experimentos/<rodada>            # uma rodada específica
make plots PLOT_ARGS="--format png svg"                      # também SVG (ou pdf)
make plots PLOT_ARGS="--transfer-version omp_gpu"            # transferência do OpenMP-GPU
```

| Figura | O que mostra |
| --- | --- |
| `strong_tempo` | `compute` contra núcleos, um painel por N, com a sequencial como referência (barra de erro = desvio) |
| `strong_speedup` / `strong_eficiencia` | speedup sobre a sequencial e eficiência (speedup / núcleos): MPI puro (c×1), OpenMP puro (1×c) e ideal |
| `strong_heatmap` | speedup de cada divisão P×T no maior N |
| `halo_comm` | `comm_ms` com halo `overlap` contra `sendrecv`, no maior N |
| `weak_eficiencia` | eficiência fraca T(1×1) / T(c) |
| `gpu_tempo` / `gpu_mcups` | `compute` e vazão contra N, um painel por número de gerações (OpenMP-GPU, CUDA e sequencial) |
| `gpu_speedup` | speedup sobre a sequencial por número de gerações: só do cálculo (em cima) e com h2d + d2h (embaixo) |
| `gpu_transferencia` | fração do tempo em h2d / cálculo / d2h, por N e gerações |
| `gpu_omp_antes_depois` (`--antes`) | speedup do OpenMP-GPU em duas rodadas de GPU (antes e depois de uma mudança), com a CUDA basic de referência |
| `strong_nos` (`--um-no`) | melhor speedup por número de núcleos na rodada de 1 nó e na de vários nós (ver a seção NPAD) |
| `cpu_x_gpu` (`--cpu`) | vazão no mesmo problema: sequencial, MPI + OpenMP com o maior número de núcleos (da rodada de CPU) e as versões de GPU, nos N e gerações em comum |

**Figuras dos slides.** As figuras finais do NPAD já geradas ficam versionadas em
[`figuras_slides/`](figuras_slides/), com um índice de qual usar em cada slide. As rodadas de CPU
e de GPU do NPAD saem em pastas separadas. As figuras
de cada suíte saem de `make plots` em cada pasta; as duas que comparam rodadas saem na pasta da
rodada de GPU:

```bash
E=results/experimentos
CPU=$E/20261207-172739_r2n53.npad.internal_slides         # CPU, 128 núcleos
GPU=$E/20261207-180452_gpunode2.npad.internal_slides      # GPU, OpenMP-GPU corrigido
ANTES=$E/20261207-172742_gpunode2.npad.internal_slides    # GPU, OpenMP-GPU antes da correção
NOS2=$E/20261207-183835_r2n00.npad.internal_slides_2nos   # CPU em 2 nós, 256 núcleos
make plots PLOT_RUN=$CPU
make plots PLOT_RUN=$NOS2 PLOT_ARGS="--um-no $CPU"
make plots PLOT_RUN=$GPU PLOT_ARGS="--antes $ANTES --cpu $CPU --rotulos 'diretiva do gcc' 'teams loop collapse(2)'"
```

(As pastas de resultados não são versionadas: copie-as do NPAD, ver a seção NPAD.)

**Baseline anômalo.** Num tamanho em que a sequencial ficou ao mesmo tempo lenta (vazão abaixo de
90% da mediana dela) e instável (desvio acima de 3%), o speedup fica inflado. O `gpu_speedup`
marca esse N com uma faixa cinza e a nota "sequencial X% mais lenta neste N", e o `tabelas.md`
avisa. Nas rodadas do NPAD isso acontece em 8192² (ver a seção 11.5 do `ACHADOS_HPC.md`).

`tabelas.md` traz as mesmas grandezas em Markdown (vírgula decimal), prontas para os slides: por N
na escalabilidade forte (com speedup também sobre o MPI 1×1), fraca, halo e GPU por gerações.

Definições: speedup = T_seq / T com a mediana de `compute_ms` (sem I/O) e a `life_seq` medida na
mesma suíte, N e gerações; eficiência = speedup / (P × T). Sem extrapolação: o speedup da GPU só
existe onde a sequencial foi medida (nos perfis `slides` e `completa`, em todos os N e gerações;
no `rapida`, só em 100 gerações); nas outras a tabela mostra "—" e os painéis de tempo e MCUPS avisam
"sequencial não medida com G gerações". O `gpu_speedup` tem uma coluna por número de gerações
medido, com o speedup só do cálculo em cima e com h2d + d2h embaixo. Cada figura leva no rodapé a rodada, o commit e a máquina de onde saiu; cada
versão tem sempre a mesma cor (no máximo três cores por figura, de uma paleta validada para
daltonismo), a sequencial é cinza e os rótulos de fim de linha trazem o nome da série.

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
make test-cuda                                    # CUDA: corretude, TIMING, extinção, gens=0 (basic e tiled)
make test-mpi                                     # MPI: matriz P x T x halo, TIMING, erros (Open MPI)
make test-omp-gpu                                 # OpenMP-GPU: corretude, TIMING, "rodou na GPU"
make test-experiments                             # script de experimentos: --quick e erros detectados
make test-plots                                   # gráficos: contas conferidas numa rodada sintética
SIM="mpirun -np 1 ./bin/life_mpi_omp" tests/run_tests.sh   # P > 1: use make test-mpi (h >= P)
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
7. **kernel vetorizado**: 240 casos (24 larguras × alturas 1, 2, 3, 5, 8 × 1 e 4 gerações) idênticos
   ao oráculo. O laço vetorizado roda w−2 iterações, então a lista inclui, para cada múltiplo m de
   16/32/64, as larguras m−1, m, m+1 e também m+1, m+2, m+3 (interior m−1, m, m+1: encaixe exato do
   vetor e sobra de uma célula), além de larguras 1 a 5, que cobrem bordas e as linhas repetidas de
   h = 1 e h = 2.

Além disso, `bin/test_life_kernel` (roda em `make test`) testa o kernel **isolado**, com as flags de
produção (laço vetorizado): todas as larguras de 1 a 520, a linha colada no fim e no início de uma
página `PROT_NONE` (qualquer leitura ou escrita fora de `[0, w)` derruba o teste com SIGSEGV, mesmo
sem alterar a saída), e os casos `up == dn` (h = 2) e `up == cur == dn` (h = 1), contra uma
referência escalar com módulo explícito. Ele existe porque **o gcc não vetoriza o laço quando há
`-fsanitize`** (medido: nem ASan, nem UBSan, nem os dois), então `make test-asan` não exerce o código
vetorizado que de fato é medido.

A bateria foi conferida com simuladores propositalmente errados (sem
fronteira toroidal; regra B36/S23): ambos são reprovados. O kernel da `life_seq` também foi
submetido a teste de mutação (borda esquerda/direita sem wrap, regra B3/S3, vizinho faltando,
colunas não calculadas, leitura 1 byte antes ou depois da linha): os 8 mutantes são reprovados pelo
`test_life_kernel`; leituras fora dos limites não alteram a saída, então só ele (páginas de guarda)
as enxerga no código vetorizado.

**Validação cruzada** (decisão da 2ª reunião: nenhuma versão está pronta sem
passar no checksum contra a sequencial):

```bash
tests/validate.sh ./bin/life_seq "mpirun -np 4 ./bin/life_mpi_omp" 100 1024 4096
tests/validate.sh ./bin/life_seq ./bin/life_cuda 500 8192
```

## Padrões grandes (demonstração)

```bash
patterns/fetch_large.sh     # baixa o OTCA metapixel da LifeWiki e converte
```

Se o site bloquear o download (403), baixe o RLE pelo navegador em
<https://conwaylife.com/wiki/OTCA_metapixel>, salve como
`patterns/large/otcametapixel.rle` e rode o script de novo.
