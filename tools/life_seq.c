/*
 * life_seq — Versão sequencial (baseline oficial de speedup) do Jogo da Vida
 * (B3/S23, Moore, toroidal). Um único thread; o kernel (life_kernel.h) é
 * escrito para o compilador vetorizar (SIMD dentro de um core). O oráculo de
 * corretude continua sendo o bin/life_ref, ingênuo de propósito.
 *
 * Uso: life_seq entrada.bin saida.bin geracoes
 *
 * Interface exigida pelos testes:
 *   <simulador> <entrada.bin> <saida.bin> <geracoes>
 * Roda exatamente <geracoes> gerações e grava a grade final em <saida.bin>.
 * Imprime o checksum FNV-1a 64-bit da grade final no stdout e uma linha TIMING
 * no stderr (contrato em include/timing.h). compute_ms mede só o laço de
 * gerações, sem I/O.
 */
#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L   /* clock_gettime com -std=c11 */
#include "grid_io.h"
#include "life_kernel.h"
#include "timing.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Executa uma geração: lê de src, escreve em dst. O cálculo de cada linha está
 * em life_kernel.h (compartilhado com as versões paralelas de CPU); aqui só se
 * escolhe de onde vêm as linhas vizinhas, com wrap toroidal em i. */
static void step(const uint8_t *src, uint8_t *dst, int32_t w, int32_t h)
{
    for (int32_t i = 0; i < h; i++) {
        const uint8_t *up  = src + (size_t)((i == 0) ? h - 1 : i - 1) * w;
        const uint8_t *cur = src + (size_t)i * w;
        const uint8_t *dn  = src + (size_t)((i + 1 == h) ? 0 : i + 1) * w;
        life_row(up, cur, dn, dst + (size_t)i * w, w);
    }
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "uso: %s entrada.bin saida.bin geracoes\n", argv[0]);
        return 2;
    }

    const double t_start = timing_now_ms();

    long gens = strtol(argv[3], NULL, 10);
    if (gens < 0) {
        fprintf(stderr, "geracoes deve ser >= 0\n");
        return 2;
    }

    int32_t w, h;
    uint8_t *cur;
    double t0 = timing_now_ms();
    int err = grid_read(argv[1], &w, &h, &cur);
    const double read_ms = timing_now_ms() - t0;
    if (err) {
        fprintf(stderr, "%s: %s\n", argv[1], grid_strerror(err));
        return 1;
    }

    size_t n = grid_cells(w, h);
    uint8_t *nxt = (uint8_t *)malloc(n);
    if (!nxt) {
        fprintf(stderr, "memoria insuficiente\n");
        free(cur);
        return 1;
    }

    t0 = timing_now_ms();
    for (long g = 0; g < gens; g++) {
        step(cur, nxt, w, h);
        uint8_t *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    const double compute_ms = timing_now_ms() - t0;

    t0 = timing_now_ms();
    err = grid_write(argv[2], w, h, cur);
    const double write_ms = timing_now_ms() - t0;
    if (err) {
        fprintf(stderr, "%s: %s\n", argv[2], grid_strerror(err));
        free(cur);
        free(nxt);
        return 1;
    }

    uint64_t csum = grid_checksum(cur, n);
    printf("checksum %016" PRIx64 "\n", csum);

    struct timing_report rep = {
        .version = "seq", .w = w, .h = h, .gens = gens, .gens_run = gens,
        .procs = 1, .threads = 1,
        .read_ms = read_ms, .h2d_ms = 0.0, .compute_ms = compute_ms,
        .d2h_ms = 0.0, .write_ms = write_ms,
        .total_ms = timing_now_ms() - t_start,
    };
    timing_print(stderr, &rep, NULL);

    free(cur);
    free(nxt);
    return 0;
}