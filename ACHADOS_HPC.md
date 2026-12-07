# Achados de HPC durante o desenvolvimento — Jogo da Vida (IMD1116)

Este documento registra o que aprendemos ao implementar as quatro versões (sequencial, MPI +
OpenMP, OpenMP em GPU e CUDA): decisões de desempenho, problemas encontrados, medições e
hipóteses ainda abertas. Serve para a equipe montar a apresentação e responder perguntas sobre
**como** chegamos aos resultados, não só quais são eles.

> **Sobre os números.** Salvo indicação, as medições são de uma máquina local: AMD Ryzen 5 5500
> (6 núcleos / 12 threads, L3 de 16 MB, 1 nó NUMA), GPU NVIDIA RTX 2060 SUPER (Turing, cc 7.5),
> Windows + WSL2, gcc 15.2, CUDA 12.4, Open MPI 4.1.6. Servem para orientar decisões e ilustrar
> tendências. **Os números dos slides vêm do NPAD**, com o mesmo procedimento: ver a
> [seção 11](#11-resultados-no-npad-07122026).
> Rodadas diferentes têm ruído (no WSL, até ±15% em execuções longas); compare números da mesma
> tabela, não de tabelas diferentes.

Índice

1. [Regras de medição que valem para todas as versões](#1-regras-de-medição-que-valem-para-todas-as-versões)
2. [Sequencial: o baseline precisa ser justo](#2-sequencial-o-baseline-precisa-ser-justo)
3. [CUDA](#3-cuda)
4. [MPI + OpenMP](#4-mpi--openmp)
5. [OpenMP em GPU](#5-openmp-em-gpu)
6. [Comparação entre as versões](#6-comparação-entre-as-versões)
7. [Os três temas pedidos no enunciado](#7-os-três-temas-pedidos-no-enunciado)
8. [Problemas de ambiente e de processo](#8-problemas-de-ambiente-e-de-processo)
9. [Hipóteses abertas e o que conferir no NPAD](#9-hipóteses-abertas-e-o-que-conferir-no-npad)
10. [Sugestões de mensagens para os slides](#10-sugestões-de-mensagens-para-os-slides)
11. [Resultados no NPAD (07/12/2026)](#11-resultados-no-npad-07122026)

---

## 1. Regras de medição que valem para todas as versões

Antes de comparar versões, foi preciso garantir que todas medem **a mesma coisa do mesmo jeito**.
Isso virou o contrato `TIMING` (`include/timing.h`, validado por `tools/timing_lib.py`).

| Regra | Por quê |
|---|---|
| `compute_ms` mede **só o laço de gerações** | O benchmark antigo cronometrava o processo inteiro, com leitura e escrita de arquivo. Com I/O no meio, o speedup mede o disco, não o paralelismo. |
| Transferências CPU↔GPU em campos próprios (`h2d_ms`, `d2h_ms`) | Permite discutir o custo do barramento separado do cálculo. |
| No MPI, `compute_ms` é o **máximo** entre os ranks, após `MPI_Barrier` | O passo BSP só termina quando o rank mais lento termina. |
| Em GPU, só parar o relógio com a GPU **sincronizada** | Lançamentos de kernel são assíncronos; sem sincronizar, mede-se só o enfileiramento. |
| **Aquecimento** antes do cronômetro | A 1ª chamada de um kernel paga carga de módulo, JIT, inicialização do runtime. |
| **Mediana** de várias execuções, descartando a 1ª | Reduz o efeito de ruído (frequência da CPU, cache de página). |
| **Checksum** igual ao da sequencial em toda execução | Nenhum tempo vale se o resultado estiver errado. Todas as tabelas deste documento passaram nisso. |
| **Nada de fallback silencioso** | A versão OpenMP-GPU aborta se o código cair na CPU; o MPI reporta o número **real** de threads. |
| Vazão em **MCUPS** (milhões de células/s) | Permite comparar grades de tamanhos diferentes. |

**Teste de mutação nos testes.** Para saber se os testes pegam erros de verdade, introduzimos
erros de propósito (mutantes) e conferimos que a suíte reprova: borda sem wrap, regra errada,
vizinho trocado no anel do MPI, última linha da faixa não recalculada, checagem de altura fora de
ordem. Todos foram reprovados. Um deles (vizinho errado no MPI) **travava** a suíte em deadlock;
por isso cada execução de MPI nos testes tem tempo limite (`timeout`), que transforma um travamento
em falha.

---

## 2. Sequencial: o baseline precisa ser justo

**Speedup = T_sequencial / T_paralelo.** Se a sequencial for lenta, todo speedup fica inflado, e
a primeira pergunta de quem assiste é "comparado com o quê?". Por isso o PR 1b otimizou a
sequencial **antes** de qualquer benchmark das versões paralelas.

### O que mudou no kernel (`include/life_kernel.h`)

- **Interior da linha sem nenhum desvio:** o wrap toroidal só é tratado nas colunas 0 e w−1.
  Sem `if` no laço interno, o compilador **vetoriza** (SIMD: várias células por instrução).
- **Soma dos 8 vizinhos em `uint8_t`:** cabe (o máximo é 8) e ocupa lanes de 8 bits. Somar em
  `int` também vetoriza, mas em lanes de 32 bits: ~4x mais lento.
- **Regra B3/S23 sem desvio:** `(n == 3) | (vivo & (n == 2))`.
- **Um único thread**, sem OpenMP nem intrinsics: a vetorização automática do compilador é aceita
  como parte de um baseline de um núcleo (e deve ser citada no relatório).
- **`-march=native` não é padrão:** um binário compilado no nó de login pode não rodar no nó de
  computação. O padrão é `-O3` genérico.

### Ganho

Medido numa VM de 1 vCPU (tabela completa no README): de **13x a 39x** conforme o tamanho e a
rodada (o baseline antigo oscila bastante). Na máquina local, a sequencial nova faz **~6,5 a 7,7
bilhões de células/s** — já perto do limite de memória (seção 4).

### Consequência para o resto do trabalho

Com um baseline rápido, o paralelismo de CPU **satura cedo** (seção 4). Isso não é defeito: é o
resultado honesto, e rende uma discussão melhor do que speedups lineares contra uma sequencial
ingênua.

### Detalhes que apareceram

- **AddressSanitizer desliga a vetorização** (medido): `make test-asan` não exercita o código
  vetorizado. Por isso existe `bin/test_life_kernel`, que testa o kernel com as flags de produção
  e páginas de guarda (detecta leitura 1 byte fora da linha).
- **Falhas de página dentro do cronômetro:** o buffer de saída (`nxt`) é alocado e só tocado na
  1ª geração, que custa ~39 ms em 8192² contra ~15 ms das seguintes (~25 ms de falhas de página
  dentro de `compute_ms`, ~1,6% em 100 gerações). Correção simples e pendente: tocar o buffer antes
  do cronômetro.
- **Anomalia em 8192²:** a sequencial fica mais lenta nesse tamanho (~5,2 bilhões de células/s,
  contra ~6,5 em 4096² e 16384²) e até mais lenta que o MPI com 1 processo e 1 thread, que usa o
  mesmo kernel. Testamos pré-tocar o buffer e imitar o layout de memória do MPI: nenhuma das duas
  explicou com clareza. **Em aberto** (seção 9).

---

## 3. CUDA

`tools/life_cuda.cu`: uma thread por célula, blocos 32×8, dois buffers residentes na GPU, duas
variantes (`basic` e `tiled`).

### Decisões

- **Grade inteira na GPU durante todas as gerações** (troca de ponteiros). Só há duas cópias da
  grade: ida e volta.
- **População fundida ao kernel de passo:** soma por warp com `__shfl_down_sync`, soma dos warps
  em memória compartilhada e **um** `atomicAdd` por bloco. Só é calculada quando pedida (última
  geração ou a cada K com `LIFE_REDUCE_EVERY`), e cada leitura de volta (`readbacks`) é síncrona.
- **Parada antecipada na extinção:** uma grade vazia continua vazia, então parar não muda a
  saída. `gens_run` registra quantas gerações rodaram de fato.

### Achados

- **Aquecimento incompleto.** O kernel existe em duas instanciações (com e sem contagem de
  população). Só a sem contagem era aquecida; a com contagem rodava pela 1ª vez **dentro** do
  cronômetro. Com o carregamento preguiçoso de módulos do CUDA 12 (e JIT de PTX em GPUs mais
  novas), essa 1ª chamada é cara. Agora as duas são aquecidas.
- **`tiled` perde para `basic`.** A intuição de livro-texto é que carregar um tile na memória
  compartilhada evita leituras repetidas da memória global. Medido (500 gerações):

  | N | basic (ms) | tiled original (ms) | tiled otimizada (ms) | tiled / basic |
  |---|---:|---:|---:|---:|
  | 4096 | 177 | 322 | 291 | 1,64× |
  | 8192 | 730 | 1272 | 1205 | 1,65× |
  | 16384 | 2990 | 5261 | 4847 | 1,62× |

  Testamos três formas de carregar o tile. A que venceu evita o módulo (`%`) no caso comum
  (−5 a 10%). As outras duas, em que só algumas threads carregam o halo, ficaram **piores**
  (+18 a 30%): o desvio entre threads de um warp custou mais que a divisão.
  **Hipótese** para a `tiled` perder: o cache L1 da GPU já aproveita o reuso dos 8 vizinhos, e a
  `tiled` ainda paga a barreira (`__syncthreads`), 33% de células extras (halo) e uma 2ª passada de
  carga com só 84 de 256 threads ativas. Não confirmada com profiler (seção 8).
- **Binário para duas GPUs.** O padrão compila código nativo para Turing (sm_75, máquina local) e
  Ampere (sm_80, A100), mais PTX para GPUs mais novas. Isso exige CUDA ≥ 11.0.
- **Compatibilidade nvcc × gcc.** O CUDA 12.4 suporta oficialmente gcc até a 13; o sistema tinha o
  15. O Makefile aceita `CUDA_CCBIN=g++-13`.
- **Limite de altura: 524.280 linhas** (65.535 blocos no eixo y × 8 linhas por bloco). Fora do
  escopo do projeto (≤ 32768), mas a entrada é recusada lendo só o cabeçalho, sem carregar a grade.

### Vazão

~41 a 49 bilhões de células/s (4096² a 16384²), **~6x a 9x a sequencial otimizada**, conforme o tamanho.

---

## 4. MPI + OpenMP

`tools/life_mpi_omp.c`, com o **mesmo kernel** da sequencial (`life_row`). Assim a comparação mede
paralelismo, não diferença de código.

### Design

- **Decomposição 1D por faixas de linhas**; o resto da divisão vai para os primeiros ranks
  (diferença máxima de 1 linha). Exige altura ≥ P.
- **Halo em anel:** cada rank guarda 2 linhas fantasma, trocadas a cada geração com os vizinhos;
  o último rank é vizinho do primeiro (fronteira toroidal).
  - `LIFE_HALO=sendrecv`: troca bloqueante e depois calcula.
  - `LIFE_HALO=overlap` (padrão): posta `Isend/Irecv`, calcula o **miolo** da faixa (que não
    depende do halo) enquanto ele chega, espera e calcula a 1ª e a última linha.
- **OpenMP** com `schedule(static)` sobre as linhas; MPI em modo `FUNNELED` (só a thread mestre
  chama MPI); buffers inicializados em paralelo (**first touch**: em máquinas NUMA a página fica
  perto da thread que a toca primeiro).
- **I/O:** o rank 0 lê e distribui (`Scatterv`), e reúne no fim (`Gatherv`).
- **Passo BSP global:** `MPI_Allreduce` da população.

### Problemas encontrados (e como foram resolvidos)

| Problema | Solução |
|---|---|
| Com **P = 2**, os vizinhos de cima e de baixo são o mesmo rank: as mensagens se confundem | A direção vai na **tag** (`TAG_TO_UP` / `TAG_TO_DOWN`) |
| `Scatterv`/`Gatherv` contam em `int`: uma grade grande passa de 2³¹ bytes | Contagens em **linhas** (tipo derivado de `w` bytes) |
| Cada rank lia argumentos e ambiente por conta própria; com ambientes diferentes, entravam em coletivas diferentes e **travavam** (demonstrado com o binário antigo: timeout) | O **rank 0 decide** e transmite a configuração com `MPI_Bcast` |
| `threads` vinha de `omp_get_max_threads()` (o pedido); com `OMP_THREAD_LIMIT=1` o TIMING dizia 4 | Reporta o tamanho **real** da equipe (`omp_get_num_threads()`) |
| `total_ms` não incluía `MPI_Init`/`MPI_Finalize` | Relógio do host do início ao fim; a linha é impressa depois do `Finalize` |
| O `run_tests.sh` tem grades de altura 1 a 3, que a versão MPI recusa com P > 1 | Suíte própria: `run_tests.sh` completo com P = 1 e uma matriz P × T × halo contra o oráculo (186 execuções: tamanhos não divisíveis por P, `h == P`, larguras 1 a 3) |
| O **bind padrão** do Open MPI prende cada rank a 1 núcleo: as threads OpenMP do rank ficam empilhadas nele | Testes com `--bind-to none`; benchmarks com `--map-by slot:PE=T --bind-to core` e `OMP_PLACES=cores OMP_PROC_BIND=close` |

### Resultados (speedup sobre a sequencial; overlap / sendrecv)

| P×T | 4096², 200 ger. | 1024², 2000 ger. |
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

### Achados

- **Satura cedo: ~1,75x com 6 núcleos em 4096².** A sequencial vetorizada já processa ~5,9
  bilhões de células/s, o que dá ~18 GB/s de tráfego de memória; as duas grades de 4096² (32 MiB)
  não cabem no L3 (16 MB). **Hipótese: limite de banda de memória.** Em 1024² (2 MiB, cabe no L3)
  escala melhor (~2,9x), mas também satura — possivelmente pela queda do clock de boost com todos
  os núcleos ativos e pela banda do L3. Não medido com contadores de hardware.
- **MPI × OpenMP (mesmo P×T):** resultados próximos numa máquina só. A diferença real deve
  aparecer entre nós diferentes.
- **overlap × sendrecv:** dentro do ruído numa máquina só (a troca de uma linha por memória
  compartilhada é barata). O ganho da sobreposição deve aparecer com vários nós no NPAD.
- **`comm_ms` cresce com P** (6×1 em 4096²: ~55 a 65 ms de ~330 ms) e é ~2 ms com P = 1. Ele
  inclui a **espera pelo vizinho mais lento**, então mede sincronização além de transferência.
- **Uma "otimização" que piorou 20%.** O revisor automático apontou que as duas linhas de borda,
  no modo overlap, abriam duas regiões OpenMP. Juntamos numa região limitada a 2 threads
  (`num_threads(2)`), e o laço ficou **até 20% mais lento** (1×6 e 2×3), provavelmente porque
  mudar o tamanho da equipe a cada geração, com threads fixadas em núcleos, reorganiza o pool de
  threads. A versão final usa uma região só com a equipe inteira, e empata com a original. Lição:
  **medir toda mudança de desempenho**, mesmo as "óbvias".

---

## 5. OpenMP em GPU

`tools/life_omp_gpu.c`, offload com diretivas `target`. Compilado aqui com gcc 15 + offload nvptx
(o mesmo código compila com `nvc -mp=gpu`).

### Design

- **Dados residentes na GPU** (`omp_target_alloc`, `is_device_ptr`, troca de ponteiros no host).
  Sem isso cada geração copiaria a grade pelo barramento.
- **Sem fallback silencioso:** se o offload falhar, o OpenMP pode rodar a região `target` **na
  CPU sem avisar**, e o tempo medido seria da CPU. O programa confere que há dispositivo e que a
  região roda nele (`omp_is_initial_device()`), e aborta caso contrário. A suíte testa a recusa
  com `OMP_TARGET_OFFLOAD=DISABLED`.

### O mapeamento do laço é o que mais importa

4096², 100 gerações:

| Diretivas | ms |
|---|---:|
| `teams distribute parallel for collapse(2)` sobre (i, j) — o "óbvio" | 900 |
| idem + `simd` | 875 |
| linhas: `teams distribute parallel for`; colunas: `simd` | 155 |
| idem + `thread_limit(256)` (**adotado**) | 141 |
| idem + `num_teams(136)` / `num_teams(1024)` | 150 / 350 |

- No gcc/nvptx, **`parallel` vira warps e `simd` vira as 32 lanes de cada warp**. Sem `simd`, cada
  warp usa uma lane só. Com linhas nos warps e colunas nas lanes, cada warp lê uma linha com
  acessos consecutivos (coalescidos).
- `collapse(2)` recupera `i` e `j` com **divisão de 64 bits por célula**, cara na GPU.
- Aumentar `num_teams` piorou: o gcc lança 1 *team* por SM (34) e emula os extras com laços.
- **Isso vale para o gcc.** Com o `nvc` (NVIDIA HPC SDK, o compilador disponível no NPAD) é o
  contrário: a forma adotada acima é a pior, e `teams loop collapse(2)` é 17 a 75× mais rápida. O
  código tem uma forma para cada compilador (`#ifdef __NVCOMPILER`); ver a seção 11.6.

### Custo fixo por geração

O OpenMP-GPU do gcc paga **~1 ms por geração** independente do tamanho da grade (com o `nvc`,
no NPAD, esse custo não existe: ~0,02 ms por geração, seção 11.6) (a CUDA lança um
kernel em ~0,02 ms). Uma região `target` vazia custa ~0,17 ms; o resto é provavelmente a
inicialização das equipes no runtime do gcc (hipótese). Esse custo é **do compilador**, não do
OpenMP: outro compilador (como o `nvc`) pode se comportar bem diferente. Além disso, cada execução
paga ~0,6 s de inicialização do runtime (fica em `total_ms`, fora de `compute_ms`).

### Problemas de compilação

- O gcc do Ubuntu liga `-fstack-protector-strong` e `-fcf-protection` por padrão, e o código para a
  GPU não os suporta (`__stack_chk_guard` não existe no dispositivo). Passar as flags só para o
  alvo da GPU (`-foffload-options`) **não funciona**: o código da GPU sai da mesma compilação do
  host (LTO). Foi preciso desligar as duas no binário inteiro.

---

## 6. Comparação entre as versões

100 gerações, mediana de 3, mesma sessão (as versões de CPU paralelas estão na seção 4, em outra
sessão):

| N | Sequencial (ms) | CUDA basic (ms) | OpenMP-GPU (ms) | OpenMP-GPU / CUDA |
|---|---:|---:|---:|---:|
| 1024 | 13,6 | 2,4 | 100,5 | 42× |
| 4096 | 257 | 41 | 142 | 3,5× |
| 8192 | 1292 | 137 | 289 | 2,1× |
| 16384 | 4148 | 547 | 781 | 1,4× |

Vazão aproximada em 4096² (bilhões de células/s): sequencial ~6,5 · MPI+OpenMP com 6 núcleos
~10 · OpenMP-GPU ~12 · CUDA ~41.

- **Em grades pequenas, a GPU via OpenMP perde até da sequencial** (custo fixo por geração).
- **A diferença OpenMP-GPU × CUDA cai** de 42x para 1,4x conforme a grade cresce.
- **A CPU paralela satura** em ~1,75x a 2,9x numa máquina de 6 núcleos.

---

## 7. Os três temas pedidos no enunciado

### Overhead de comunicação (MPI)

- Medido em `comm_ms` (troca de halo + `Allreduce`, máximo entre os ranks).
- Cresce com o número de processos: ~2 ms com P = 1; ~55 a 65 ms de ~330 ms com P = 6 em 4096²
  (~17 a 19% do tempo).
- Inclui a espera pelo rank mais lento, então mistura transferência e sincronização.
- A sobreposição (overlap) não ajudou numa máquina só; o teste certo é com vários nós.
- A redução global a cada geração (`LIFE_REDUCE_EVERY=1`) é um ponto de sincronização extra; com
  `K=0` só existe na última geração. Comparar `K=0` com `K=1` isola o custo do passo BSP global.

### Balanceamento de carga

- No Jogo da Vida denso, **o custo por célula é uniforme** (o kernel não tem desvio por estado),
  então não há desequilíbrio por padrão de células vivas.
- A única fonte estrutural é o **resto da divisão**: com h não divisível por P, alguns ranks têm 1
  linha a mais (diferença máxima de 1 linha, desprezível nas grades do projeto).
- O que pesa de verdade é **afinidade e NUMA**: sem bind correto, threads de ranks diferentes
  disputam os mesmos núcleos (o bind padrão do Open MPI empilha as threads OpenMP de um rank num
  único núcleo). First touch garante que cada página fique perto da thread que a usa.
- Como `compute_ms` é o máximo entre os ranks e `comm_ms` inclui espera, um desequilíbrio aparece
  como `comm_ms` alto nos ranks mais rápidos.

### Transferência CPU ↔ GPU

- As duas versões de GPU mantêm a grade residente: só há **uma cópia de ida e uma de volta**.
- `h2d + d2h` (CUDA): ~0,7 ms em 1024²; ~4 ms em 4096²; ~68 ms em 16384². Iguais na
  OpenMP-GPU (mesmo barramento, mesmos bytes).
- Em 16384² com 100 gerações, a transferência é ~12% do tempo de cálculo da CUDA; com mais
  gerações ela se dilui. O experimento do PR 5 varia as gerações (10, 100, 1000) para mostrar
  a partir de quando a transferência é amortizada.
- Se a grade fosse copiada a cada geração, o tempo seria dominado pela cópia: por isso "dados
  residentes" é a decisão de projeto mais importante nas duas versões de GPU.

---

## 8. Problemas de ambiente e de processo

### Ambiente (máquina local, WSL2)

- **Profiler da GPU bloqueado:** o Nsight Compute (`ncu`) retorna `ERR_NVGPUCTRPERM` no WSL
  (contadores de desempenho bloqueados; liberar no Painel de Controle da NVIDIA, no Windows). O
  Nsight Systems (`nsys`) instalado não tem o importador de relatórios. Por isso as explicações de
  desempenho da GPU estão marcadas como **hipóteses**.
- **`sudo` sem terminal:** o pacote de offload do gcc teve de ser instalado num terminal à parte
  (ou com `wsl -u root` a partir do Windows).
- **Open MPI fora do `PATH`** (instalado em `~/.local/openmpi`): o Makefile aceita `MPICC=...`.
- **O `make` não rastreia mudança de flags:** ao trocar `CUDA_ARCH`, `OPT` ou o compilador, é
  preciso apagar o binário (ou `make clean`).
- **Ruído do WSL:** até ±15% entre execuções longas; usamos medianas e execuções intercaladas para
  comparações finas.

### Processo

- **Revisão automática (Qodo) em todo PR**, com resposta em commit próprio. Ela encontrou, entre
  outros: deadlock por configuração divergente entre ranks, número de threads reportado errado,
  testes que passavam por timeout, documentação afirmando como fato o que era hipótese. **Toda
  sugestão de desempenho foi medida antes de aceitar** (uma delas piorou 20%, seção 4).
- **Sem force-push depois da revisão:** conflitos entre PRs foram resolvidos com *merge* da
  `main` na branch, preservando o histórico que os revisores comentaram.
- **Números antes/depois em todo PR de desempenho**, com as medições descritas para reprodução.

---

## 9. Hipóteses abertas e o que conferir no NPAD

Atualizado com as rodadas do NPAD de 07/12 (seção 11).

| Item | Situação depois do NPAD | Como confirmar ou avançar |
|---|---|---|
| Rede entre nós (MPI em 2 nós) | **Medido** (11.9): com o mesmo total de núcleos, 2 nós ficam a ±10% de 1 nó; 256 núcleos dão 123× em 16384² | Mais nós (4) e grades maiores, se houver tempo |
| `tiled` perde para `basic` na CUDA por causa do L1 | Resultado **confirmado** na A100 (1,4×); a causa segue hipótese | Nsight Compute num job de GPU do NPAD: `l1tex__t_sector_hit_rate.pct` e paradas em barreira, nas duas variantes |
| CPU satura por banda de memória | **Reforçada duas vezes**: 16384² para em ~2× de 2 a 16 núcleos (11.1); com 2 nós e o mesmo total, ~4× (11.9): o limite é por nó | STREAM com 8 núcleos num chiplet × 8 núcleos espalhados |
| Efeito de cache com 128 núcleos (512 MiB de L3) | **Nova hipótese** para os 75× em 16384² | Mesmo teste de banda; comparar 16384² com uma grade que não caiba na L3 somada (32768²) |
| Patamar da escalabilidade fraca a partir de 16 núcleos | **Nova hipótese** (banda por chiplet, NUMA) | Mapear ranks por chiplet e por soquete; medir com `numactl` |
| 1×128 em 4096² cai para 21,8 (MPI puro: 55,7) | **Nova hipótese** (NUMA: memória de um processo num soquete só) | Repetir com `numactl --interleave=all` ou com 2×64 |
| `comm_ms` alto em divisões intermediárias | **Reinterpretado**: é espera, não transferência (11.3) | Medir separadamente o tempo de espera e o da troca (ex.: `MPI_Wtime` antes e depois do `Waitall`, por rank) |
| Custo fixo de ~1 ms/geração do OpenMP-GPU | **Resolvido**: é do runtime do gcc; no `nvc` não existe | — |
| Mapeamento do OpenMP-GPU | **Resolvido**: uma diretiva por compilador (11.6, PR #16) | — |
| Sequencial mais lenta em 8192² | **Confirmada** no NPAD (4% a 23%, desvio alto); causa em aberto (11.5) | `perf stat` (falhas de página, dTLB); 8000² e 8256²; THP `never` × `always` |
| Ganho do overlap no MPI | **Depende do regime** (11.9): nulo em 1 nó; com 2 nós, +12% (mediana) em 4096², e até 30% **pior** em 16384² com 128 a 256 ranks | Por que piora: medir o `Waitall` à parte, testar `MPI_Test` durante o cálculo do interior |
| Velocidade diferente entre nós iguais | **Nova** (11.9): sequencial 17% mais rápida no r2n00 que no r2n53 | Rodar a sequencial em vários nós da `amd-512` no mesmo job; ver frequência (`turbostat`) |
| Kernel CUDA não usa a banda da A100 | **Nova hipótese** (~0,3 de ~2 TB/s) | Nsight Compute: vazão de memória e instruções por célula |
| Módulos, filas e compiladores do NPAD | **Resolvido** (README, seção NPAD; 11.8) | — |

---

## 10. Sugestões de mensagens para os slides

1. **"Medimos contra um baseline justo."** A sequencial foi otimizada (vetorizada) antes de
   qualquer speedup: 13x a 39x mais rápida que a primeira versão. Sem isso, todos os speedups
   seriam inflados.
2. **"Correção antes de desempenho."** Toda medição passou pelo checksum contra a sequencial;
   os testes foram validados com mutantes.
3. **"A CPU satura cedo porque o baseline é rápido."** ~1,75x com 6 núcleos em 4096² aponta para
   limite de memória, não para código paralelo ruim.
4. **"Na GPU, dados residentes são obrigatórios."** Uma cópia de ida e uma de volta; o resto do
   tempo é cálculo.
5. **"Diretivas não são mágica."** No OpenMP-GPU, o mapeamento do laço mudou o tempo em 6x
   (900 → 141 ms); o compilador ainda deixa um custo fixo por geração que a CUDA não tem.
6. **"Otimização de livro nem sempre ganha."** A `tiled` da CUDA perde para a `basic`; uma
   "melhoria" sugerida no MPI piorou 20%. Por isso medimos toda mudança.
7. **"Comunicação e sincronização aparecem com P."** `comm_ms` chega a ~17-19% do tempo com 6
   processos numa máquina. Em 2 nós pela InfiniBand, a rede custou pouco: ±10% contra 1 nó com o
   mesmo total de núcleos (11.9).
8. **"Escalabilidade depende do hardware, não só do código."** No EPYC, 16384² para em ~2× até 16
   núcleos (banda de memória por chiplet) e chega a 75× com 128 (o problema passa a caber nos 512
   MiB de L3 somados). Mesmo código, curvas bem diferentes por tamanho.
9. **"Num nó, só o total de núcleos importa."** MPI puro, OpenMP puro e híbrido dão o mesmo speedup
   com o mesmo P×T (mapa de calor). Com 2 nós, a divisão passa a importar (até 1,7× entre a
   pior e a melhor), e o meio-termo híbrido (64 ranks por nó × 2 threads) é o melhor (11.9).
10. **"Comunicação alta pode ser espera."** O `comm_ms` chegou a 49% sem mudar o tempo total: é
    sincronização com ranks mais lentos, não custo de transferência.
11. **"Portabilidade de código não é portabilidade de desempenho."** A mesma diretiva OpenMP foi a
    melhor no gcc e a pior no `nvc`; com a diretiva certa para cada um, o OpenMP-GPU foi de 0,1× a
    ~15× a sequencial na A100.
12. **"A transferência só compensa com trabalho suficiente."** Com 10 gerações, ~70% do tempo da GPU
    é cópia; com 100, ~22%.
13. **"Um nó de CPU grande pode ganhar de uma GPU com um kernel simples."** 128 núcleos fizeram o
    16384² ~2,8× mais rápido que o nosso CUDA na A100, que usa só ~15% da banda da placa. Bom ponto
    para debater custo, energia e o quanto cada versão foi otimizada.
14. **"Um segundo nó traz mais memória, não só mais núcleos."** Com 2 nós, o 16384² ficou até 2,2×
    mais rápido com o **mesmo** número de núcleos, e 256 núcleos chegaram a 123×. É a melhor prova
    de que o patamar é banda de memória por nó (`strong_nos`).
15. **"Sobrepor comunicação e cálculo ajuda quando há rede e pouco cálculo."** O overlap não muda
    nada num nó; em 2 nós, ganha 12% (mediana) em 4096² e chega a perder 30% em 16384² com muitos
    ranks. Técnica certa depende do regime.

---

## 11. Resultados no NPAD (07/12/2026)

Rodadas do perfil `slides` (5 medidas por configuração, mediana de `compute_ms`, checksum igual ao
da sequencial em **todas** as execuções):

| Rodada | Nó | Pasta em `results/experimentos/` |
|---|---|---|
| CPU (strong + weak), 146 configurações, 26 min | `amd-512`: 2 × AMD EPYC 7713 (128 núcleos físicos, 8 chiplets de 8 núcleos por soquete, 32 MiB de L3 por chiplet, 512 MiB de L3 no total), nó exclusivo | `20261207-172739_r2n53.npad.internal_slides` |
| GPU, 48 configurações, 9,5 min (OpenMP-GPU **antes** da correção para o `nvc`) | `gpu-4-a100`: NVIDIA A100-SXM4 80 GB, nó compartilhado | `20261207-172742_gpunode2.npad.internal_slides` |
| GPU, 48 configurações, 7 min (OpenMP-GPU **corrigido**; é a rodada dos slides) | idem | `20261207-180452_gpunode2.npad.internal_slides` |
| CPU em **2 nós** (strong + weak), 162 configurações, 30 min | 2 nós `amd-512` exclusivos (r2n00 e r2n01), ligados por InfiniBand; ranks divididos igualmente entre os nós | `20261207-183835_r2n00.npad.internal_slides_2nos` |

As figuras e tabelas dessas rodadas estão em [`figuras_slides/`](figuras_slides/), com um
índice de qual usar em cada slide.

Binding conferido no log do job (`--report-bindings`): cada rank em núcleos próprios; com 2×64,
um rank por soquete. Na rodada de 2 nós, o log também mostra quantos ranks ficaram em cada nó.

### 11.1 Escalabilidade forte (CPU)

Melhor divisão P×T para cada número de núcleos; speedup sobre a sequencial (eficiência):

| Núcleos | 4096² | 16384² |
|---:|---|---|
| 1 | 1,0 (1,05) | 1,0 (1,02) |
| 2 | 2,1 (1,04) | 2,0 (0,98) |
| 4 | 4,1 (1,02) | 2,1 (0,53) |
| 8 | 7,8 (0,97) | 2,1 (0,26) |
| 16 | 13,6 (0,85) | 2,3 (0,15) |
| 32 | 17,8 (0,56) | 5,3 (0,16) |
| 64 | 41,8 (0,65) | 14,5 (0,23) |
| 128 | **59,3** (0,46) | **74,7** (0,58) |

- **4096² escala quase linearmente até 8 núcleos** e depois perde eficiência: com 128 núcleos
  cada rank fica com 32 linhas, e sincronização e comunicação passam a pesar.
- **16384² estaciona em ~2× entre 2 e 16 núcleos e dispara a partir de 32.** Hipótese (não
  medida com contadores):
  - até 8 núcleos tudo roda num chiplet só, cuja ligação com a memória (uma por chiplet) satura;
    a sequencial vetorizada já usa boa parte dela sozinha;
  - cada chiplet novo traz a própria ligação e a própria L3, e o tempo volta a cair;
  - com 128 núcleos, as duas grades de 16384² (512 MiB) cabem nos 512 MiB de L3 somados: o
    cálculo deixa de depender da memória principal. Daí a eficiência de 0,58 com 128 núcleos,
    maior que com 16 ou 32.
  - Na máquina local (6 núcleos, 16 MB de L3) a saturação perto de 4 núcleos é a mesma; o NPAD
    mostra o outro lado, o efeito de cache ao somar muitos chiplets.
  - Como conferir: medir banda (STREAM) com 8 núcleos num chiplet só e com 8 núcleos em chiplets
    diferentes (`--map-by` espalhado); se a hipótese vale, o segundo caso escala bem mais.
- **Para os slides:** speedup e eficiência não são uma propriedade só do código; dependem de
  quanto do problema cabe em cache e de quanta banda cada núcleo tem.

### 11.2 MPI × OpenMP: num nó, só o total de núcleos importa

No mapa de calor P × T (`strong_heatmap.png`, 16384²), cada diagonal (mesmo P×T) tem praticamente
o mesmo speedup: com 128 núcleos, 128×1 = 59,7; 64×2 = 68,6; 32×4 = 74,3; 16×8 = 74,7; 8×16 =
69,3; 1×128 = 67,6. MPI puro e OpenMP puro também ficam juntos no gráfico de speedup.

- **Num nó só, dividir os núcleos entre processos MPI e threads OpenMP quase não muda o
  resultado.** A troca de halo entre ranks no mesmo nó passa por memória compartilhada e é barata
  perto do cálculo.
- A divisão híbrida deve importar com **vários nós** (MPI entre nós, OpenMP dentro). Não medimos:
  os jobs usam um nó.
- Exceção em 4096² com 128 núcleos: OpenMP puro (1×128) cai para 21,8, contra 55,7 do MPI puro.
  Com 4096 linhas para 128 threads de um processo só, cruzando os dois soquetes, a memória de um
  processo fica num soquete só (first touch) e metade das threads lê do outro (hipótese: NUMA).

### 11.3 Comunicação: `comm_ms` alto é espera, não transferência

16384², halo overlap. `comm_ms` (troca de halo + `Allreduce`, máximo entre os ranks) em relação
ao `compute_ms`:

| P×T | compute (ms) | comm (ms) | comm / compute |
|---|---:|---:|---:|
| 2×8 | 1859 | 11 | 1% |
| 8×2 | 1847 | 583 | 32% |
| 16×1 | 1851 | 639 | 35% |
| 16×2 | 815 | 397 | 49% |
| 32×2 | 300 | 146 | 48% |
| 16×8 | 58 | 5 | 9% |

- Com o mesmo número de núcleos, o tempo total é o mesmo (2×8, 4×4, 8×2 e 16×1 ficam todos em
  ~1,85 s), mas o `comm_ms` vai de 1% a 35%.
- Ou seja, o `comm_ms` alto **não atrasa o cálculo**: é sobretudo **espera** por ranks mais lentos,
  que o relógio registra dentro da comunicação. A linha de halo tem só 16 KiB.
- Hipótese para os ranks desiguais: quando a banda de memória satura (11.1), ranks no mesmo
  chiplet competem por ela e terminam a geração em tempos diferentes.
- **Overlap × sendrecv:** o `compute_ms` ficou igual (diferença ≤ 1%) nas 28 divisões. Sem custo
  real de transferência para esconder, a sobreposição não tem o que ganhar num nó só.
- **Para os slides:** uma métrica de "comunicação" que inclui espera precisa ser lida junto com o
  tempo total; o mesmo vale para o desequilíbrio de carga, que aparece como espera.

### 11.4 Escalabilidade fraca (CPU)

8192 colunas × 2048 linhas por núcleo, 100 gerações (MPI puro e OpenMP puro iguais):

| Núcleos | 1 | 2 | 4 | 8 | 16 a 128 |
|---|---:|---:|---:|---:|---:|
| compute (ms) | 272 | 282 | 433 | 1018 | ~1900 |
| eficiência fraca | 1,00 | 0,96 | 0,63 | 0,27 | 0,14 |

- O tempo cresce até 16 núcleos e depois **fica constante até 128**.
- Leitura (hipótese, a mesma de 11.1): enquanto os núcleos dividem a mesma ligação com a memória, o
  trabalho por núcleo é o mesmo, mas a banda por núcleo cai; a partir de 16 núcleos cada chiplet
  novo traz a própria banda, e o tempo para de crescer.
- Ponto a conferir: por que o patamar é ~1,9 s com 16 núcleos (2 chiplets) e ~1,0 s com 8 (1
  chiplet). Uma possibilidade é a memória de um soquete (NUMA): as grades grandes passam do que
  cabe perto dos primeiros chiplets.

### 11.5 Sequencial e o baseline

- **A anomalia de 8192² se repete no NPAD.** A sequencial é mais lenta por célula nesse tamanho, e
  com desvio-padrão bem maior que nos outros, nas duas máquinas e em todas as rodadas:

  | Rodada | 4096² | 8192² | 16384² | desvio em 8192² (outros tamanhos) |
  |---|---:|---:|---:|---|
  | Local, Ryzen 5 5500 (suíte strong) | 6589 | **4463** | 6650 | 164 ms em 1504 (≤ 98) |
  | NPAD, EPYC 7713 (GPU, 1ª rodada) | 5746 | **5527** | 6256 | 113 ms em 1214 (≤ 10) |
  | NPAD, EPYC 7713 (GPU, 2ª rodada) | 6016 | **4794** | 6236 | 87 ms em 1400 (≤ 26) |

  Valores em MCUPS (milhões de células por segundo), 100 gerações.
  - Não é a largura: o weak usa 8192 colunas × 2048 linhas e roda a ~7000 MCUPS na máquina local.
    Depende do tamanho total da grade (64 MiB por buffer).
  - Não é ruído de uma máquina só: aparece em dois processadores diferentes.
  - Já descartados na máquina local (seção 2): pré-tocar o buffer e imitar o layout do MPI.
  - Hipóteses a testar: páginas grandes transparentes (THP) alocadas ou não conforme o tamanho
    (o desvio alto sugere algo que varia de execução para execução); conflito de conjuntos de cache
    ou de TLB com o passo de 8192 bytes entre linhas, que no 8192² se soma a um conjunto de
    trabalho que não cabe na L3. Como testar: `perf stat` (falhas de página, dTLB) em 8192² ×
    4096²; rodar 8000² e 8256²; repetir com `THP=never` e `always`.
  - **Efeito no trabalho:** os speedups em 8192² ficam um pouco inflados (o baseline está ~20% mais
    lento ali). Os slides de GPU devem destacar 4096², 16384² e 32768², ou avisar isso.
- **MPI 1×1 × sequencial (NPAD):** a 1×1 ficou 2% a 5% mais rápida (4096²: 264 × 277 ms; 16384²:
  4198 × 4296 ms). Mesmo kernel; layout de memória um pouco diferente (linhas fantasma). Sem
  efeito nas conclusões.
- **Falhas de página na 1ª geração** (seção 2): continuam dentro de `compute_ms` (~1,6% em 100
  gerações). Correção pendente: tocar o buffer de saída antes do cronômetro.

### 11.6 GPU (A100)

Rodada `20261207-180452_gpunode2.npad.internal_slides`. Speedup sobre a sequencial do mesmo nó:

| N | CUDA basic | CUDA tiled | OpenMP-GPU antes (`nvc`) | OpenMP-GPU corrigido (`nvc`) |
|---|---:|---:|---:|---:|
| 1024² | 19,6 | 17,0 | 0,12 | 9,7 |
| 4096² | 25,9 | 17,9 | 0,49 | 14,1 |
| 8192² | 33,3 | 24,0 | 1,01 | 20,2 |
| 16384² | 26,2 | 18,6 | 1,27 | 15,6 |
| 32768² | 25,7 | 18,3 | 1,64 | 15,5 |

100 gerações, só o cálculo (`compute_ms`). Em 8192² o speedup fica inflado pela anomalia da
sequencial (11.5).

**CUDA**
- **`basic` ganha da `tiled` também na A100:** a `tiled` leva 1,4× o tempo da `basic` (na RTX 2060
  SUPER eram 1,6×). Duas arquiteturas diferentes (Turing e Ampere), o mesmo resultado. A hipótese
  do cache L1 (seção 3) continua sem profiler; o Nsight Compute pode rodar num job do NPAD.
- **Vazão:** 147 a 163 bilhões de células/s (RTX 2060 SUPER: 41 a 49), ~3,4× a GPU local. A banda
  de memória da A100 é ~4,5× a da RTX 2060 SUPER.
- **O kernel não usa a banda da A100.** 160 bilhões de células/s × ~2 bytes por célula dá ~0,3 TB/s,
  contra ~2 TB/s da memória da A100. O kernel lê 1 byte por célula, com 9 leituras por célula
  passando pelo cache; o limite deve ser instrução/latência, não memória (hipótese, sem profiler).
  Versões com várias células por thread, leituras vetorizadas ou bits empacotados seriam o próximo
  passo; ficaram fora do escopo.

**OpenMP-GPU: o mapeamento depende do compilador**
- No NPAD o OpenMP-GPU é compilado com o `nvc` (o gcc 14.2 de lá não tem offload). Com a diretiva
  pensada para o gcc, o `nvc` deixava cada thread percorrendo uma linha inteira: **mais lento que a
  sequencial** até 4096² e no máximo 1,7× nos tamanhos grandes.
- Com `teams loop collapse(2)` só para o `nvc` (`#ifdef __NVCOMPILER`, PR #16), o tempo caiu de 17
  a 75 vezes: agora o OpenMP-GPU leva ~1,5 a 2× o tempo da CUDA basic e fica perto da `tiled`.
- No gcc acontece o contrário: o `collapse(2)` deixa tudo até 11× mais lento (seção 5), porque o
  gcc espalha o `simd` interno pelas threads de um warp e o `collapse` desfaz isso.
- **O custo fixo de ~1 ms por geração era do runtime do gcc:** com o `nvc`, 1024² × 100 gerações
  leva 1,9 ms no total (~0,02 ms por geração, como a CUDA).
- **Para os slides:** "portabilidade de código não é portabilidade de desempenho". O mesmo código
  OpenMP, com a mesma diretiva, foi o melhor num compilador e o pior no outro.

**Transferência CPU ↔ GPU** (CUDA basic; as outras versões ficam parecidas):

| Gerações | fração do tempo nas cópias | speedup só do cálculo → com cópias (32768²) |
|---|---:|---|
| 10 | ~70% | 24,4 → 7,4 |
| 100 | ~22% | 25,7 → 20,2 |

- Banda efetiva das cópias: ~8 GB/s em 1024² a ~13 GB/s em 32768² (memória do host comum, não
  fixada; o barramento permite mais). Na máquina local era ~8 GB/s.
- Com 10 gerações a cópia domina; com 100 ela já pesa só ~1/5. Com mais gerações, o custo se
  dilui ainda mais: a cópia é feita uma vez, e o cálculo cresce com as gerações.
- Melhoria possível, fora do escopo: memória fixada (`cudaMallocHost`) para acelerar as cópias.

### 11.7 CPU (128 núcleos) × GPU (A100)

16384², 100 gerações, só o cálculo:

| Versão | compute | bilhões de células/s |
|---|---:|---:|
| Sequencial (1 núcleo) | 4296 ms | 6,2 |
| MPI + OpenMP, 16×8 (128 núcleos) | **58 ms** | **467** |
| CUDA basic (A100) | 164 ms | 163 |
| OpenMP-GPU corrigido (A100) | 275 ms | 98 |

- **Um nó de 128 núcleos fez o 16384² ~2,8× mais rápido que o nosso CUDA na A100.** Em 4096²
  também (4,7 × 10,8 ms).
- Não é uma conclusão de que "CPU é melhor que GPU": nesse tamanho a CPU se beneficia dos 512 MiB
  de L3 somados (11.1), e o nosso kernel CUDA não usa a banda da A100 (11.6).
- Comparação justa precisaria considerar também custo e energia (um nó com 2 processadores de 64
  núcleos × 1 GPU) e um kernel de GPU otimizado. É um bom ponto de debate.

### 11.8 Problemas de ambiente no NPAD

| Problema | Solução |
|---|---|
| `module` não existe em shell não interativo | Jobs com `#!/bin/bash -l`; por `ssh`, `bash -l -c "..."` |
| Open MPI 5.0.10 do NPAD não linka (falta `libxpmem`) | Open MPI 4.1.8 (mesma série usada localmente, 4.1.6) |
| `nvcc` 12.6 recusa gcc > 13 | gcc 8.5 do sistema como compilador host (`CUDA_CCBIN=/usr/bin/g++`) |
| gcc 14.2 do NPAD sem offload para GPU | OpenMP-GPU com o `nvc` 24.11 (e a diretiva própria dele, 11.6) |
| Sem GPU no nó de login, o `nvc` não acha o driver | Versão do CUDA explícita (`-gpu=cc80,cuda12.6`); o job compila no nó com GPU |
| Python do sistema é o 3.6 | Módulo `softwares/python/3.13.7-gnu8` |
| Dois jobs ao mesmo tempo apagavam o `bin/` um do outro | Cada job compila numa cópia própria (`.work/<job>/`); sopas e cache de referência gravados de forma atômica |
| Nós de computação sem `git` | Commit lido direto de `.git`; "mudanças locais" fica desconhecido no `meta.json` |
| Partição `gpu-4-a100` pode cancelar jobs após 6 h | Limite do job de GPU em 6 h; perfil `slides` leva ~7 min |
| QOS preemptível | `raw.csv` gravado a cada execução: o que já rodou fica |
| Sem matplotlib no NPAD | Gráficos feitos na máquina local, depois de copiar a rodada |

### 11.9 Dois nós (MPI entre máquinas)

A rodada de 2 nós usa as mesmas grades da rodada de 1 nó, de 2 a 256 núcleos. **Toda** configuração
usa os dois nós: P é par, e cada nó recebe P/2 ranks (`--map-by ppr:{P/2}:node:PE={T}`). Assim, cada
medição troca halos pela InfiniBand. O log do job confirma a divisão (128+128, 16+16 e 1+1
ranks). Todas as 162 configurações bateram o checksum da sequencial.

**Cuidado ao comparar as rodadas: os nós não são iguais.** A sequencial levou 3582 ms em 16384² no
r2n00 e 4296 ms no r2n53, o nó da rodada de 1 nó: 17% de diferença no mesmo hardware nominal. Se cada
rodada for dividida pela própria sequencial, essa diferença se mistura com o efeito de usar mais
nós. Por isso a figura `strong_nos` (opção `--um-no`) compara **tempos**, ou speedups sobre uma base
só: a sequencial da rodada de 1 nó.

**Escalabilidade forte, melhor divisão P×T em cada número de núcleos.** A tabela mostra a razão
T(1 nó) / T(2 nós); acima de 1, os 2 nós são mais rápidos:

| Núcleos | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096²: T(1 nó) / T(2 nós) | 1,02 | 1,04 | 1,07 | 1,10 | 1,18 | 1,01 | 0,90 | — |
| 16384²: T(1 nó) / T(2 nós) | 1,04 | **1,86** | **2,19** | **1,76** | 1,00 | 0,99 | 0,95 | — |
| 4096²: speedup (base 1 nó) | 2,1 | 4,2 | 8,3 | 15,0 | 21,0 | 42,3 | 53,6 | **63,5** |
| 16384²: speedup (base 1 nó) | 2,0 | 3,9 | 4,5 | 4,1 | 5,3 | 14,4 | 70,9 | **123,4** |

1. **Com o mesmo número de núcleos, a rede custa pouco.** Em quase todas as contagens, 2 nós ficam
   a menos de 10% de 1 nó. A maior perda é de 10%, com 128 núcleos em 4096², onde cada rank calcula
   pouco e a troca pela rede pesa mais.
2. **O patamar de 16384² é por nó: é a evidência mais forte da hipótese de banda de memória.** Com 1
   nó, o 16384² fica em ~2× de 2 a 16 núcleos. Com 2 nós e o mesmo total de núcleos, fica em ~4×:
   1,8 a 2,2 vezes mais rápido. O código e a divisão são os mesmos; a diferença é que cada nó traz a
   própria ligação com a memória. Com o binding em sequência, os primeiros núcleos de cada nó caem
   no mesmo chiplet, então 2 nós dobram os chiplets (e a banda) em uso. Se o limite fosse do
   algoritmo ou da comunicação, um segundo nó não ajudaria.
3. **Com 256 núcleos, o 16384² chega a 123× sobre a sequencial do nó de 1 nó** (35 ms contra 57,5
   ms com 128 núcleos num nó, 1,65× mais rápido). Ainda escala, porque cada rank segue com trabalho
   suficiente e a grade se espalha por 1 GiB de L3 somada. O 4096² quase não ganha (4,4 ms contra
   4,7 ms): a grade é pequena demais para 256 núcleos.
4. A partir de 32 núcleos, a curva dos 2 nós coincide com a de 1 nó: os dois passam a usar todos os
   chiplets disponíveis em proporção.

**Overlap × sendrecv: com rede, o overlap passa a valer a pena, mas não sempre.**

| | 1 nó | 2 nós |
|---|---|---|
| 4096²: mediana de T(sendrecv) / T(overlap) | 1,01 (iguais) | **1,12** (overlap 12% mais rápido) |
| 4096²: divisões em que o overlap ganha por mais de 5% | 6 de 28 | **26 de 36** (até 1,64× em 16×16) |
| 16384²: divisões em que o overlap ganha / perde por mais de 5% | 0 / 1 | 2 / 7 (perde ~30% em 256×1 e 128×2) |

- **Em 4096²**, cada rank calcula pouco, e a troca pela InfiniBand é uma fração maior do tempo.
  Calcular o interior enquanto as bordas viajam esconde essa troca. É o caso que motivou o overlap,
  e ele só apareceu com mais de um nó.
- **Em 16384² com muitos ranks**, o overlap perde até ~30%. Hipótese: a sobreposição exige uma
  passada separada nas bordas (o interior e as duas linhas de borda em laços diferentes). Com
  blocos de 64 a 128 linhas por rank, esse custo extra de cache supera a troca escondida. Outra
  possibilidade: o UCX só avança a comunicação dentro das chamadas MPI, e não há chamada durante
  o cálculo do interior. Conferir com `MPI_Test` no meio do cálculo, ou medindo à parte o tempo do
  `Waitall`.
- **Conclusão para os slides:** a técnica certa depende do regime. O overlap ajuda quando a
  comunicação pela rede é uma parte relevante do tempo (problema pequeno por rank). Quando o
  cálculo domina, o overlap não ajuda e pode atrapalhar.

**MPI × OpenMP entre nós: a divisão importa mais.** No mesmo total de núcleos, a pior divisão
custa mais que em 1 nó:
- **Diferença entre a pior e a melhor divisão:**

  | Grade | 1 nó, 128 núcleos | 2 nós, 256 núcleos |
  |---|---:|---:|
  | 16384² | 1,25× | 1,41× |
  | 4096² | 2,72× (ver a nota) | 1,70× |

  Nota: em 1 nó, o pior caso do 4096² é o 1×128, explicado à parte (NUMA, hipótese).
- **Melhor divisão com 256 núcleos:** 128×2, ou seja, 64 ranks por nó com 2 threads.
- **Piores divisões com 256 núcleos:**
  - MPI puro, com 256 ranks: mais mensagens e o overlap pior;
  - 4×64: 2 ranks por nó, com 64 threads cada um atravessando os dois soquetes.
- **Leitura:** entre nós, o meio-termo híbrido ganha, como a teoria prevê. Mas o ganho sobre o
  MPI puro é moderado nesta grade, e a divisão errada custa até 1,7×.

**Escalabilidade fraca em 2 nós.** Grade de 8192 × 2048 linhas por núcleo; T(1) = sequencial,
porque não existe 1×1 com 2 nós:

| Núcleos (total) | 2 | 4 | 8 | 16 | 32 a 256 |
|---|---:|---:|---:|---:|---:|
| compute em 2 nós (ms) | 274 | 283 | 437 a 448 | ~1060 | ~1910 a 1950 |
| compute em 1 nó com o mesmo total (ms) | 282 | 433 | 1018 | ~1900 | ~1900 a 1930 |

- **Com c núcleos em 2 nós, o tempo é o de c/2 núcleos em 1 nó:** 4 núcleos em 2 nós ≈ 2 núcleos
  em 1 nó, 8 ≈ 4, 16 ≈ 8. O que cresce com os núcleos é a disputa **dentro de cada nó** (banda de
  memória), não a comunicação. É o mesmo efeito do item 2 da escalabilidade forte, agora na
  fraca.
- **De 32 até 256 núcleos o tempo fica constante** (~1,9 s). Dobrar os núcleos e a grade de 128
  para 256 mudou o tempo em menos de 2%. A escalabilidade fraca **entre** nós é praticamente
  perfeita; a perda toda acontece dentro do nó.
- O `comm_ms` do MPI puro continua alto (até 824 ms com 256×1, contra ~27 ms no híbrido 2×128),
  sem mudar o tempo total. Continua sendo espera (11.3), agora também entre nós.
- Ponto a conferir: com 1 rank por nó (2×1), o `comm_ms` do 16384² foi de 340 ms, contra 11 ms com
  2×1 num nó. Para 100 trocas de duas linhas de 16 KiB, é tempo demais para ser transferência pela
  InfiniBand. A hipótese mais provável é espera pelo nó mais lento: os nós diferem até 17% em
  velocidade, como mostra a sequencial.

**Figuras** (pasta da rodada de 2 nós):
- `strong_nos`, comparação com a rodada de 1 nó; gerada com
  `make plots PLOT_RUN=<rodada de 2 nós> PLOT_ARGS="--um-no <rodada de 1 nó>"`;
- `strong_speedup` e `strong_heatmap` (todas as divisões P×T);
- `halo_comm`;
- `weak_eficiencia`, em que a série "OpenMP puro" vira "1 rank por nó".

### 11.10 Local × NPAD: o que se confirmou, o que mudou, o que é novo

| Tema | Máquina local (6 núcleos, RTX 2060 SUPER) | NPAD (128 núcleos, A100) | Relação |
|---|---|---|---|
| Sequencial (vazão) | 6,6 a 8,2 bilhões de células/s | 5,7 a 6,3 | Um núcleo do Ryzen é mais rápido (clock maior). Por isso os speedups são sempre sobre a sequencial **da mesma máquina** |
| Anomalia em 8192² | ~30% mais lenta, desvio alto | 4% a 23% mais lenta, desvio alto | **Confirmada**: não é da máquina; causa em aberto (11.5) |
| CPU satura por banda de memória | ~1,75× com 6 núcleos em 4096² | 16384² para em ~2× de 2 a 16 núcleos num nó e em ~4× com 2 nós; 4096² (cabe na L3 de um chiplet) escala até 8 | **Reforçada**: o patamar é por nó (11.9); falta STREAM |
| Efeito de cache em escala | não aparece (16 MB de L3) | 16384² vai a 75× com 128 núcleos (512 MiB de L3) | **Novo** |
| MPI × OpenMP com o mesmo P×T | resultados próximos | iguais em quase todas as divisões até 128 | **Confirmado**; exceção nova: 1×128 em 4096² (NUMA, hipótese) |
| Overlap × sendrecv | dentro do ruído | 1 nó: iguais nas 28 divisões. 2 nós: overlap 12% mais rápido (mediana) em 4096²; até 30% mais lento em 16384² com 128 a 256 ranks | **Novo**: o overlap só aparece com rede e pouco cálculo por rank (11.9) |
| `comm_ms` | 17 a 19% com P = 6 | até 49%, mas sem mudar o tempo total | **Reinterpretado**: é sobretudo espera, não transferência |
| Escalabilidade fraca | até 6 núcleos | cresce até 16 núcleos e fica estável até 128; em 2 nós, estável de 32 a 256, e c núcleos em 2 nós ≈ c/2 em 1 nó | **Novo**: a perda é dentro do nó (banda), entre nós quase não há perda (11.9) |
| CUDA `basic` × `tiled` | `tiled` 1,6× mais lenta | `tiled` 1,4× mais lenta | **Confirmado** em outra arquitetura; causa ainda sem profiler |
| Vazão da CUDA | 41 a 49 bilhões/s | 147 a 163 bilhões/s | ~3,4× (a banda é ~4,5×): o kernel não é limitado pela memória (hipótese) |
| OpenMP-GPU | gcc: forma "linhas + `simd`" a melhor; ~1 ms fixo por geração | `nvc`: a mesma forma era a pior; `teams loop collapse(2)` 17 a 75× mais rápida, sem custo fixo | **Novo**: o mapeamento ideal depende do compilador; o custo fixo era do gcc |
| Transferência | ~8 GB/s | ~8 a 13 GB/s; 70% do tempo com 10 gerações, 22% com 100 | **Confirmado**: dados residentes e mais gerações amortizam a cópia |
| CPU × GPU | 6 núcleos perdem para a GPU | 128 núcleos ganham do nosso CUDA em 4096² e 16384² | **Novo**, com ressalvas (11.7) |
