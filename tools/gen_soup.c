/*
 * gen_soup — gera uma "sopa" aleatória no formato grid.bin.
 *
 * Uso:  gen_soup -n N [-H altura] [-d densidade] [-s semente] -o saida.bin
 *
 *   -n N        largura (e altura, se -H não for dado)
 *   -H altura   altura (padrão: N)
 *   -d dens     probabilidade de célula viva, em [0,1] (padrão 0.35)
 *   -s semente  semente inteira de 64 bits (padrão 42)
 *   -o arquivo  arquivo de saída
 *
 * Reprodutibilidade: o gerador é o xoshiro256** inicializado por splitmix64
 * a partir da semente — NÃO depende de rand() nem da libc, então a mesma
 * (N, H, d, semente) gera o mesmo arquivo em qualquer máquina.
 * Cada saída de 64 bits produz 2 células: metade baixa, depois metade alta;
 * a célula é viva se a metade de 32 bits for < floor(d * 2^32).
 *
 * A grade é gerada e gravada linha a linha (memória O(N)), então funciona
 * para 32768² (1 GiB) sem precisar de 1 GiB de RAM.
 */
#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L
#include "grid_io.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint64_t s[4];

static uint64_t splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static inline uint64_t xoshiro_next(void)
{
    uint64_t result = rotl(s[1] * 5, 7) * 9;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return result;
}

static void usage(const char *prog)
{
    fprintf(stderr,
            "uso: %s -n N [-H altura] [-d densidade] [-s semente] -o saida.bin\n", prog);
    exit(2);
}

int main(int argc, char **argv)
{
    long n = 0, height = 0;
    double density = 0.35;
    uint64_t seed = 42;
    const char *out = NULL;
    int opt;

    while ((opt = getopt(argc, argv, "n:H:d:s:o:h")) != -1) {
        switch (opt) {
        case 'n': n = strtol(optarg, NULL, 10); break;
        case 'H': height = strtol(optarg, NULL, 10); break;
        case 'd': density = strtod(optarg, NULL); break;
        case 's': seed = strtoull(optarg, NULL, 10); break;
        case 'o': out = optarg; break;
        default: usage(argv[0]);
        }
    }
    if (height == 0) height = n;
    if (n <= 0 || height <= 0 || n > GRID_MAX_DIM || height > GRID_MAX_DIM || !out)
        usage(argv[0]);
    if (density < 0.0 || density > 1.0) {
        fprintf(stderr, "densidade deve estar em [0,1]\n");
        return 2;
    }

    /* limiar de 32 bits; d = 1 tratado à parte (2^32 não cabe em uint32) */
    int all_alive = density >= 1.0;
    uint32_t threshold = all_alive ? 0 : (uint32_t)(density * 4294967296.0);

    uint64_t sm = seed;
    for (int i = 0; i < 4; i++) s[i] = splitmix64(&sm);

    int err;
    FILE *f = grid_open_write(out, (int32_t)n, (int32_t)height, &err);
    if (!f) {
        fprintf(stderr, "%s: %s\n", out, grid_strerror(err));
        return 1;
    }

    uint8_t *row = malloc((size_t)n);
    if (!row) { fprintf(stderr, "memoria insuficiente\n"); return 1; }

    uint64_t pop = 0, h = GRID_CHECKSUM_INIT;
    uint64_t r = 0;
    int have_high = 0;   /* metade alta de r ainda não usada */

    for (long y = 0; y < height; y++) {
        for (long x = 0; x < n; x++) {
            uint32_t v;
            if (have_high) {
                v = (uint32_t)(r >> 32);
                have_high = 0;
            } else {
                r = xoshiro_next();
                v = (uint32_t)r;
                have_high = 1;
            }
            uint8_t c = all_alive ? 1 : (v < threshold);
            row[x] = c;
            pop += c;
        }
        h = grid_checksum_update(h, row, (size_t)n);
        if (fwrite(row, 1, (size_t)n, f) != (size_t)n) {
            fprintf(stderr, "%s: %s\n", out, grid_strerror(GRID_ERR_IO));
            return 1;
        }
    }
    free(row);
    if (fclose(f) != 0) {
        fprintf(stderr, "%s: %s\n", out, grid_strerror(GRID_ERR_IO));
        return 1;
    }

    double total = (double)n * (double)height;
    fprintf(stderr, "%s: %ldx%ld, semente %" PRIu64 ", populacao %" PRIu64
            " (%.4f), checksum %016" PRIx64 "\n",
            out, n, height, seed, pop, pop / total, h);
    return 0;
}
