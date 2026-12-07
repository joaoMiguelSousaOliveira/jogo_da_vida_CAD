# Resultados — 20261207-180452_gpunode2.npad.internal_slides

- Máquina: AMD EPYC 7713 64-Core Processor, 8 núcleos físicos; GPU: NVIDIA A100-SXM4-80GB, 560.35.03, 81920 MiB, 8.0
- Commit: `b56fe35571c6` (sem registro de mudanças não commitadas)
- Data: 2026-12-07T18:04:54; 5 medidas por configuração (mediana; desvio padrão amostral)
- `compute` exclui I/O; speedup = T_seq / T, eficiência = speedup / (P × T)

### GPU, 10 gerações

| N | versão | h2d (ms) | compute (ms) | desvio (ms) | d2h (ms) | MCUPS | speedup (cálculo) | speedup (com transferências) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | Sequencial (baseline) | 0,0 | 2,2 | 0,0 | 0,0 | 4782 | 1,00 | 1,00 |
| 1024 | CUDA basic | 0,1 | 0,1 | 0,0 | 0,1 | 94269 | 19,71 | 5,81 |
| 1024 | CUDA tiled | 0,1 | 0,1 | 0,0 | 0,1 | 83020 | 17,36 | 5,94 |
| 1024 | OpenMP-GPU | 0,1 | 0,2 | 0,1 | 0,1 | 50710 | 10,60 | 4,96 |
| 2048 | Sequencial (baseline) | 0,0 | 7,6 | 0,1 | 0,0 | 5535 | 1,00 | 1,00 |
| 2048 | CUDA basic | 0,5 | 0,3 | 0,0 | 0,5 | 140409 | 25,37 | 5,96 |
| 2048 | CUDA tiled | 0,4 | 0,3 | 0,0 | 0,4 | 123840 | 22,37 | 6,66 |
| 2048 | OpenMP-GPU | 0,3 | 0,5 | 0,0 | 0,4 | 78670 | 14,21 | 6,30 |
| 4096 | Sequencial (baseline) | 0,0 | 29,8 | 0,3 | 0,0 | 5626 | 1,00 | 1,00 |
| 4096 | CUDA basic | 1,9 | 1,1 | 0,1 | 1,5 | 150992 | 26,84 | 6,64 |
| 4096 | CUDA tiled | 1,6 | 1,6 | 0,0 | 1,5 | 107927 | 19,18 | 6,47 |
| 4096 | OpenMP-GPU | 0,9 | 1,9 | 0,0 | 1,4 | 90639 | 16,11 | 7,14 |
| 8192 | Sequencial (baseline) | 0,0 | 137,7 | 12,8 | 0,0 | 4872 | 1,00 | 1,00 |
| 8192 | CUDA basic | 5,7 | 4,6 | 0,0 | 5,7 | 146116 | 29,99 | 8,63 |
| 8192 | CUDA tiled | 5,7 | 6,4 | 0,0 | 6,2 | 104657 | 21,48 | 7,54 |
| 8192 | OpenMP-GPU | 4,6 | 7,1 | 0,4 | 6,3 | 94585 | 19,41 | 7,66 |
| 16384 | Sequencial (baseline) | 0,0 | 447,7 | 0,6 | 0,0 | 5995 | 1,00 | 1,00 |
| 16384 | CUDA basic | 21,3 | 18,2 | 0,8 | 21,8 | 147188 | 24,55 | 7,30 |
| 16384 | CUDA tiled | 20,6 | 23,4 | 1,0 | 22,5 | 114531 | 19,10 | 6,73 |
| 16384 | OpenMP-GPU | 20,2 | 29,9 | 0,5 | 25,4 | 89751 | 14,97 | 5,93 |
| 32768 | Sequencial (baseline) | 0,0 | 1778,8 | 0,5 | 0,0 | 6036 | 1,00 | 1,00 |
| 32768 | CUDA basic | 80,3 | 72,9 | 2,5 | 88,1 | 147215 | 24,39 | 7,37 |
| 32768 | CUDA tiled | 80,4 | 102,1 | 0,0 | 93,2 | 105125 | 17,41 | 6,45 |
| 32768 | OpenMP-GPU | 79,0 | 119,7 | 3,4 | 99,1 | 89688 | 14,86 | 5,97 |

**Baseline anômalo em 8192²:** a sequencial ficou 13% mais lenta que a mediana dela (desvio de 9%); os speedups desse tamanho ficam inflados.

### GPU, 100 gerações

| N | versão | h2d (ms) | compute (ms) | desvio (ms) | d2h (ms) | MCUPS | speedup (cálculo) | speedup (com transferências) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | Sequencial (baseline) | 0,0 | 18,3 | 0,0 | 0,0 | 5722 | 1,00 | 1,00 |
| 1024 | CUDA basic | 0,1 | 0,9 | 0,0 | 0,1 | 111932 | 19,56 | 15,19 |
| 1024 | CUDA tiled | 0,1 | 1,1 | 0,0 | 0,1 | 97425 | 17,03 | 13,78 |
| 1024 | OpenMP-GPU | 0,1 | 1,9 | 0,0 | 0,1 | 55336 | 9,67 | 8,66 |
| 2048 | Sequencial (baseline) | 0,0 | 68,5 | 0,1 | 0,0 | 6127 | 1,00 | 1,00 |
| 2048 | CUDA basic | 0,4 | 2,8 | 0,0 | 0,4 | 149894 | 24,46 | 18,85 |
| 2048 | CUDA tiled | 0,4 | 3,2 | 0,0 | 0,4 | 132352 | 21,60 | 17,20 |
| 2048 | OpenMP-GPU | 0,3 | 5,1 | 0,1 | 0,4 | 82257 | 13,42 | 11,84 |
| 4096 | Sequencial (baseline) | 0,0 | 278,9 | 0,3 | 0,0 | 6016 | 1,00 | 1,00 |
| 4096 | CUDA basic | 1,6 | 10,8 | 0,4 | 1,5 | 155572 | 25,86 | 20,11 |
| 4096 | CUDA tiled | 1,6 | 15,5 | 0,3 | 1,5 | 107989 | 17,95 | 14,99 |
| 4096 | OpenMP-GPU | 0,9 | 19,8 | 1,0 | 1,4 | 84551 | 14,05 | 12,57 |
| 8192 | Sequencial (baseline) | 0,0 | 1399,9 | 86,5 | 0,0 | 4794 | 1,00 | 1,00 |
| 8192 | CUDA basic | 5,6 | 42,0 | 1,7 | 6,1 | 159637 | 33,30 | 26,02 |
| 8192 | CUDA tiled | 5,7 | 58,4 | 2,6 | 5,5 | 114973 | 23,98 | 20,14 |
| 8192 | OpenMP-GPU | 4,6 | 69,4 | 3,1 | 5,7 | 96652 | 20,16 | 17,55 |
| 16384 | Sequencial (baseline) | 0,0 | 4304,3 | 2,3 | 0,0 | 6236 | 1,00 | 1,00 |
| 16384 | CUDA basic | 20,5 | 164,3 | 0,0 | 24,8 | 163361 | 26,19 | 20,53 |
| 16384 | CUDA tiled | 20,6 | 230,9 | 0,0 | 24,2 | 116241 | 18,64 | 15,61 |
| 16384 | OpenMP-GPU | 20,5 | 275,1 | 0,0 | 23,9 | 97582 | 15,65 | 13,47 |
| 32768 | Sequencial (baseline) | 0,0 | 17144,1 | 26,3 | 0,0 | 6263 | 1,00 | 1,00 |
| 32768 | CUDA basic | 80,7 | 665,9 | 2,8 | 103,9 | 161240 | 25,74 | 20,16 |
| 32768 | CUDA tiled | 80,1 | 935,7 | 4,1 | 102,5 | 114749 | 18,32 | 15,33 |
| 32768 | OpenMP-GPU | 79,3 | 1102,8 | 1,9 | 88,3 | 97369 | 15,55 | 13,50 |

**Baseline anômalo em 8192²:** a sequencial ficou 21% mais lenta que a mediana dela (desvio de 6%); os speedups desse tamanho ficam inflados.

### OpenMP-GPU: antes × depois

Antes: `20261207-172742_gpunode2.npad.internal_slides`. Depois: `20261207-180452_gpunode2.npad.internal_slides`. Speedup sobre a sequencial da mesma rodada (só cálculo).

| N | gerações | antes | depois | ganho (antes / depois, em tempo) | CUDA basic |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 10 | 0,13 | 10,60 | 81,3× | 19,71 |
| 2048 | 10 | 0,23 | 14,21 | 62,3× | 25,37 |
| 4096 | 10 | 0,51 | 16,11 | 31,3× | 26,84 |
| 8192 | 10 | 1,18 | 19,41 | 16,5× | 29,99 |
| 16384 | 10 | 1,33 | 14,97 | 11,3× | 24,55 |
| 32768 | 10 | 1,68 | 14,86 | 8,8× | 24,39 |
| 1024 | 100 | 0,12 | 9,67 | 79,2× | 19,56 |
| 2048 | 100 | 0,23 | 13,42 | 59,3× | 24,46 |
| 4096 | 100 | 0,49 | 14,05 | 28,9× | 25,86 |
| 8192 | 100 | 1,01 | 20,16 | 20,1× | 33,30 |
| 16384 | 100 | 1,27 | 15,65 | 12,3× | 26,19 |
| 32768 | 100 | 1,64 | 15,55 | 9,5× | 25,74 |

### CPU × GPU no mesmo problema

CPU: `20261207-172739_r2n53.npad.internal_slides` (AMD EPYC 7713 64-Core Processor). GPU: `20261207-180452_gpunode2.npad.internal_slides` (NVIDIA A100-SXM4-80GB). Só cálculo; speedup sobre a sequencial da rodada de CPU.

| N | gerações | versão | compute (ms) | bilhões de células/s | speedup |
| ---: | ---: | --- | ---: | ---: | ---: |
| 4096 | 100 | Sequencial (1 núcleo) | 277,2 | 6,1 | 1,00 |
| 4096 | 100 | MPI + OpenMP (128 núcleos, 8×16) | 4,7 | 358,9 | 59,28 |
| 4096 | 100 | CUDA basic | 10,8 | 155,6 | 25,70 |
| 4096 | 100 | CUDA tiled | 15,5 | 108,0 | 17,84 |
| 4096 | 100 | OpenMP-GPU | 19,8 | 84,6 | 13,97 |
| 16384 | 100 | Sequencial (1 núcleo) | 4296,1 | 6,2 | 1,00 |
| 16384 | 100 | MPI + OpenMP (128 núcleos, 16×8) | 57,5 | 466,7 | 74,69 |
| 16384 | 100 | CUDA basic | 164,3 | 163,4 | 26,14 |
| 16384 | 100 | CUDA tiled | 230,9 | 116,2 | 18,60 |
| 16384 | 100 | OpenMP-GPU | 275,1 | 97,6 | 15,62 |
