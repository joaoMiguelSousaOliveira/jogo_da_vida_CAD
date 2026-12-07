# Figuras e tabelas para os slides

Figuras finais das rodadas do NPAD (07/12/2026), prontas para os slides. Cada pasta tem um
`tabelas.md` com os mesmos números em Markdown, com vírgula decimal. A discussão de cada resultado
está na seção 11 do [`ACHADOS_HPC.md`](../ACHADOS_HPC.md). As mensagens sugeridas para os slides
estão na seção 10.

Todas as medições: perfil `slides`, 5 medidas por configuração, mediana de `compute_ms` (sem
I/O), checksum igual ao da sequencial em todas as execuções. O rodapé de cada figura traz a
rodada, o commit e a máquina de onde ela saiu.

| Pasta | Rodada | Máquina |
|---|---|---|
| [`cpu_1_no/`](cpu_1_no/) | `20261207-172739_r2n53.npad.internal_slides` | 1 nó `amd-512`: 2 × AMD EPYC 7713, 128 núcleos |
| [`cpu_2_nos/`](cpu_2_nos/) | `20261207-183835_r2n00.npad.internal_slides_2nos` | 2 nós `amd-512` (256 núcleos) ligados por InfiniBand |
| [`gpu/`](gpu/) | `20261207-180452_gpunode2.npad.internal_slides` (antes: `20261207-172742_gpunode2...`) | NVIDIA A100-SXM4 80 GB |

## Quais usar

Sugestão de ordem. As marcadas com **(principal)** são as que contam a história; as outras servem de
apoio ou para responder perguntas.

### CPU: MPI + OpenMP num nó

| Figura | O que mostra | Número para o slide | ACHADOS |
|---|---|---|---|
| [`strong_speedup`](cpu_1_no/strong_speedup.png) **(principal)** | speedup contra núcleos, 4096² e 16384² | 16384²: ~2× de 2 a 16 núcleos, 74,7× com 128; 4096²: 59,3× | 11.1 |
| [`strong_heatmap`](cpu_1_no/strong_heatmap.png) **(principal)** | speedup de cada divisão P × T em 16384² | mesma diagonal (mesmo P×T), mesmo speedup | 11.2 |
| [`weak_eficiencia`](cpu_1_no/weak_eficiencia.png) **(principal)** | eficiência fraca | cai até 16 núcleos e fica estável até 128 | 11.4 |
| [`strong_eficiencia`](cpu_1_no/strong_eficiencia.png) | eficiência (speedup / núcleos) | | 11.1 |
| [`strong_tempo`](cpu_1_no/strong_tempo.png) | tempo absoluto | | 11.1 |
| [`halo_comm`](cpu_1_no/halo_comm.png) | `comm_ms` com overlap e com sendrecv | `comm_ms` alto sem mudar o tempo total: é espera | 11.3 |

### CPU: dois nós

| Figura | O que mostra | Número para o slide | ACHADOS |
|---|---|---|---|
| [`strong_nos`](cpu_2_nos/strong_nos.png) **(principal)** | melhor divisão por número de núcleos, 1 nó × 2 nós, sobre a **mesma** sequencial | 16384² até 2,2× mais rápido em 2 nós com os mesmos núcleos; 123× com 256 | 11.9 |
| [`halo_comm`](cpu_2_nos/halo_comm.png) **(principal)** | overlap × sendrecv entre nós | 4096²: overlap 12% mais rápido (mediana), até 1,6×; 16384² com muitos ranks: até 30% mais lento | 11.9 |
| [`weak_eficiencia`](cpu_2_nos/weak_eficiencia.png) | eficiência fraca em 2 nós (T(1) = sequencial) | tempo constante de 32 a 256 núcleos | 11.9 |
| [`strong_heatmap`](cpu_2_nos/strong_heatmap.png) | todas as divisões P × T até 256 | melhor: 128×2; a divisão errada custa até 1,7× | 11.9 |
| [`strong_speedup`](cpu_2_nos/strong_speedup.png), [`strong_eficiencia`](cpu_2_nos/strong_eficiencia.png), [`strong_tempo`](cpu_2_nos/strong_tempo.png) | as mesmas da rodada de 1 nó, em 2 nós | speedup sobre a sequencial do **próprio** nó (ver o cuidado abaixo) | 11.9 |

**Cuidado:** os nós da `amd-512` não têm a mesma velocidade: a sequencial foi 17% mais rápida no
nó da rodada de 2 nós. Para comparar 1 nó com 2 nós, use a `strong_nos`, que usa uma base só, e
não os speedups de pastas diferentes.

### GPU e comparação geral

| Figura | O que mostra | Número para o slide | ACHADOS |
|---|---|---|---|
| [`gpu_speedup`](gpu/gpu_speedup.png) **(principal)** | speedup sobre a sequencial, só do cálculo e com as cópias | 100 gerações: CUDA basic ~26×, tiled ~18×, OpenMP-GPU ~10–20× | 11.6 |
| [`gpu_transferencia`](gpu/gpu_transferencia.png) **(principal)** | fração do tempo em cópia e em cálculo | 10 gerações: ~70% do tempo é cópia; 100: ~22% | 11.6 |
| [`gpu_omp_antes_depois`](gpu/gpu_omp_antes_depois.png) **(principal)** | OpenMP-GPU com a diretiva do gcc × `teams loop collapse(2)` | 0,1–1,7× → ~15× | 11.6 |
| [`cpu_x_gpu`](gpu/cpu_x_gpu.png) **(principal)** | vazão no mesmo problema: sequencial, 128 núcleos e GPU | 16384²: 128 núcleos 467 bilhões de células/s, CUDA basic 163 | 11.7 |
| [`gpu_tempo`](gpu/gpu_tempo.png), [`gpu_mcups`](gpu/gpu_mcups.png) | tempo e vazão contra N | | 11.6 |

No `gpu_speedup`, a faixa cinza em 8192² marca um tamanho em que a sequencial ficou mais lenta e
instável. O pico de speedup ali não é mérito da GPU (ACHADOS 11.5).

## Como regenerar

As rodadas brutas não são versionadas: ficam em `results/experimentos/`, copiadas do NPAD (ver a
seção NPAD do README). Com elas no lugar:

```bash
E=results/experimentos
CPU=$E/20261207-172739_r2n53.npad.internal_slides
NOS2=$E/20261207-183835_r2n00.npad.internal_slides_2nos
GPU=$E/20261207-180452_gpunode2.npad.internal_slides
ANTES=$E/20261207-172742_gpunode2.npad.internal_slides
make plots PLOT_RUN=$CPU
make plots PLOT_RUN=$NOS2 PLOT_ARGS="--um-no $CPU"
make plots PLOT_RUN=$GPU PLOT_ARGS="--antes $ANTES --cpu $CPU --rotulos 'diretiva do gcc' 'teams loop collapse(2)'"
cp $CPU/figuras/* figuras_slides/cpu_1_no/
cp $NOS2/figuras/* figuras_slides/cpu_2_nos/
cp $GPU/figuras/* figuras_slides/gpu/
```
