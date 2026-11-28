/*
 * life_ref — ORÁCULO DE TESTE (não é a versão sequencial do projeto).
 *
 * Implementação propositalmente ingênua e independente do Jogo da Vida
 * (B3/S23, vizinhança de Moore, fronteira toroidal), usada apenas para
 * validar as ferramentas e os testes de padrões. O baseline oficial de
 * desempenho é a versão sequencial do projeto.
 *
 * Uso:  life_ref entrada.bin saida.bin geracoes
 *
 * Esta é também a interface de linha de comando esperada pelos testes
 * (tests/run_tests.sh) para qualquer simulador:
 *     <simulador> <entrada.bin> <saida.bin> <geracoes>
 */
#define _FILE_OFFSET_BITS 64
#include "grid_io.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "uso: %s entrada.bin saida.bin geracoes\n", argv[0]);
        return 2;
    }
    long gens = strtol(argv[3], NULL, 10);

    int32_t w, h;
    uint8_t *cur;
    int err = grid_read(argv[1], &w, &h, &cur);
    if (err) { fprintf(stderr, "%s: %s\n", argv[1], grid_strerror(err)); return 1; }

    uint8_t *nxt = malloc(grid_cells(w, h));
    if (!nxt) { fprintf(stderr, "memoria insuficiente\n"); return 1; }

    for (long g = 0; g < gens; g++) {
        for (int32_t i = 0; i < h; i++) {
            for (int32_t j = 0; j < w; j++) {
                int n = 0;
                for (int di = -1; di <= 1; di++)
                    for (int dj = -1; dj <= 1; dj++) {
                        if (di == 0 && dj == 0) continue;
                        int32_t r = (i + di + h) % h, c = (j + dj + w) % w;
                        n += cur[(size_t)r * w + c];
                    }
                uint8_t alive = cur[(size_t)i * w + j];
                nxt[(size_t)i * w + j] = (n == 3) || (alive && n == 2);
            }
        }
        uint8_t *t = cur; cur = nxt; nxt = t;
    }

    err = grid_write(argv[2], w, h, cur);
    if (err) { fprintf(stderr, "%s: %s\n", argv[2], grid_strerror(err)); return 1; }
    printf("populacao %" PRIu64 "\n", grid_population(cur, grid_cells(w, h)));
    free(cur);
    free(nxt);
    return 0;
}
