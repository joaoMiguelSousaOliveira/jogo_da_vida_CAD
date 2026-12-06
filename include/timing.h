/*
 * timing.h — contrato de medição de tempo de TODAS as versões (IMD1116).
 *
 * Cada simulador (sequencial, MPI+OpenMP, OpenMP-GPU, CUDA) imprime no STDERR
 * exatamente UMA linha, com este formato (campos em ordem fixa, key=value):
 *
 *   TIMING version=<v> w=<N> h=<N> gens=<G> gens_run=<G> procs=<P> threads=<T>
 *          read_ms=<ms> h2d_ms=<ms> compute_ms=<ms> d2h_ms=<ms>
 *          write_ms=<ms> total_ms=<ms> [campos extras key=value ...]
 *
 * (numa única linha). Campos extras opcionais vêm DEPOIS dos obrigatórios;
 * quem lê (tools/timing_lib.py) trata a linha como um dicionário key=value.
 *
 * Significado dos tempos (todos em milissegundos, relógio de parede, impressos
 * com 6 casas = resolução de 1 ns, para não zerar execuções muito curtas):
 *
 *   read_ms     leitura da entrada (disco -> memória do host); no MPI, inclui
 *               a distribuição das faixas entre os ranks
 *   h2d_ms      cópia host -> dispositivo (GPU). 0 em versões só de CPU
 *   compute_ms  APENAS o laço de gerações (troca de halo e redução global
 *               contam aqui no MPI: são parte do passo BSP). É esta a
 *               métrica usada para speedup e eficiência
 *   d2h_ms      cópia dispositivo -> host. 0 em versões só de CPU
 *   write_ms    escrita da saída (no MPI, inclui o gather)
 *   total_ms    do início ao fim do programa, incluindo o checksum
 *
 * Regras:
 *   - No MPI só o rank 0 imprime a linha; compute_ms é o MÁXIMO entre ranks
 *     (o passo BSP só termina quando o mais lento termina).
 *   - Em GPU, compute_ms só vale se a GPU foi sincronizada antes de parar o
 *     relógio (cudaEvent + cudaEventSynchronize, ou omp target + taskwait).
 *   - O stdout continua tendo SÓ a linha "checksum <hex>" (os testes dependem
 *     disso); todo tempo vai para o stderr.
 *   - Medir só depois de um aquecimento quando a versão tiver custo de
 *     primeira chamada (JIT, carga preguiçosa de módulos, alocação do runtime).
 *
 * Uso:
 *   #define _POSIX_C_SOURCE 200809L   (ANTES de qualquer #include, com -std=c11)
 *   #include "timing.h"
 *   double t0 = timing_now_ms();  ...  double dt = timing_now_ms() - t0;
 *   timing_print(stderr, &rep, NULL);        // ou com extras: "variant=tiled"
 *
 * Em MPI, use MPI_Wtime()*1e3 no lugar de timing_now_ms() e preencha a
 * estrutura normalmente; timing_print só formata a linha.
 *
 * Pode ser incluído em C, C++ e CUDA (nvcc).
 */
#ifndef TIMING_H
#define TIMING_H

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

struct timing_report {
    const char *version;   /* "seq", "mpi_omp", "omp_gpu", "cuda_basic", "cuda_tiled" */
    int32_t w, h;
    long gens;             /* gerações pedidas na linha de comando            */
    long gens_run;         /* gerações realmente executadas (<= gens)         */
    int procs;             /* processos MPI (1 se não usa MPI)                */
    int threads;           /* threads OpenMP por processo (1 se não usa)      */
    double read_ms, h2d_ms, compute_ms, d2h_ms, write_ms, total_ms;
};

/* Relógio monotônico (não sofre ajuste de NTP) em milissegundos. */
static inline double timing_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* Imprime a linha TIMING. `extra` (pode ser NULL) é anexado ao final,
 * já no formato "k=v k2=v2". */
static inline void timing_print(FILE *f, const struct timing_report *t, const char *extra)
{
    fprintf(f,
            "TIMING version=%s w=%" PRId32 " h=%" PRId32 " gens=%ld gens_run=%ld"
            " procs=%d threads=%d"
            " read_ms=%.6f h2d_ms=%.6f compute_ms=%.6f d2h_ms=%.6f"
            " write_ms=%.6f total_ms=%.6f%s%s\n",
            t->version, t->w, t->h, t->gens, t->gens_run, t->procs, t->threads,
            t->read_ms, t->h2d_ms, t->compute_ms, t->d2h_ms, t->write_ms,
            t->total_ms, (extra && *extra) ? " " : "", (extra && *extra) ? extra : "");
}

#endif /* TIMING_H */
