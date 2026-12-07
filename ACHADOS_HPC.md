# Achados de HPC durante o desenvolvimento — Jogo da Vida (IMD1116)

Este documento registra o que aprendemos ao implementar as quatro versões (sequencial, MPI +
OpenMP, OpenMP em GPU e CUDA): decisões de desempenho, problemas encontrados, medições e
hipóteses ainda abertas. Serve para a equipe montar a apresentação e responder perguntas sobre
**como** chegamos aos resultados, não só quais são eles.

> **Sobre os números.** Salvo indicação, as medições são de uma máquina local: AMD Ryzen 5 5500
> (6 núcleos / 12 threads, L3 de 16 MB, 1 nó NUMA), GPU NVIDIA RTX 2060 SUPER (Turing, cc 7.5),
> Windows + WSL2, gcc 15.2, CUDA 12.4, Open MPI 4.1.6. Servem para orientar decisões e ilustrar
> tendências. **Os números dos slides precisam ser refeitos no NPAD**, com o mesmo procedimento.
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

### Custo fixo por geração

O OpenMP-GPU do gcc paga **~1 ms por geração** independente do tamanho da grade (a CUDA lança um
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

| Item | Situação | Como confirmar |
|---|---|---|
| `tiled` perde para `basic` na CUDA por causa do L1 | Hipótese | Nsight Compute: `l1tex__t_sector_hit_rate.pct` e paradas em barreira, nas duas variantes |
| CPU satura por banda de memória | Hipótese | Medir banda (ex.: STREAM) no nó e comparar com o tráfego estimado; contadores de memória |
| Custo fixo de ~1 ms/geração do OpenMP-GPU | Medido no gcc; causa provável no runtime | Medir com o compilador disponível no NPAD (`nvc`, clang ou gcc) |
| Sequencial mais lenta em 8192² | Sem explicação | Repetir no NPAD com várias rodadas; se persistir, investigar layout/cache |
| Ganho do overlap no MPI | Sem efeito numa máquina | Rodar com ranks em **nós diferentes** |
| Módulos, filas e compiladores do NPAD | A confirmar | `module avail`; documentar no README |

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
   processos numa máquina; com vários nós, o efeito deve crescer — e é aí que a sobreposição
   pode ajudar.
