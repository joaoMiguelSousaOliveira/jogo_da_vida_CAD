/*
 * life_seq — Versão sequencial baseline do Jogo da Vida (B3/S23, Moore, toroidal).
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
#include "timing.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Conta vizinhos vivos para a célula (i, j) com fronteira toroidal.
 * A grade é armazenada em row-major: índice = i * w + j. */
static inline int count_neighbors(const uint8_t *grid, int32_t w, int32_t h,
                                  int32_t i, int32_t j)
{
    int n = 0;
    int32_t im1 = (i == 0) ? h - 1 : i - 1;
    int32_t ip1 = (i + 1 == h) ? 0 : i + 1;
    int32_t jm1 = (j == 0) ? w - 1 : j - 1;
    int32_t jp1 = (j + 1 == w) ? 0 : j + 1;

    n += grid[(size_t)im1 * w + jm1];
    n += grid[(size_t)im1 * w + j];
    n += grid[(size_t)im1 * w + jp1];
    n += grid[(size_t)i  * w + jm1];
    n += grid[(size_t)i  * w + jp1];
    n += grid[(size_t)ip1 * w + jm1];
    n += grid[(size_t)ip1 * w + j];
    n += grid[(size_t)ip1 * w + jp1];

    return n;
}

/* Executa uma geração: lê de src, escreve em dst. */
static void step(const uint8_t *src, uint8_t *dst, int32_t w, int32_t h)
{
    for (int32_t i = 0; i < h; i++) {
        size_t row_base = (size_t)i * w;
        for (int32_t j = 0; j < w; j++) {
            int n = count_neighbors(src, w, h, i, j);
            uint8_t alive = src[row_base + j];
            dst[row_base + j] = (n == 3) || (alive && n == 2);
        }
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