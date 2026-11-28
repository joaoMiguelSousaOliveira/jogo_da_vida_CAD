/*
 * gridsum — checksum, população e dimensões de arquivos grid.bin.
 *
 * Uso:  gridsum [-s] arquivo.bin [...]
 *
 * Saída (uma linha por arquivo, formato estável para scripts):
 *     <checksum FNV-1a 64 em hex>  <largura>x<altura>  pop=<vivas>  <arquivo>
 *
 *   -s  também desenha a grade em ASCII ('#' viva, '.' morta) se ela tiver
 *       no máximo 200 colunas e 200 linhas — útil para depurar padrões.
 *
 * O arquivo é lido em blocos, então funciona para grades de vários GiB.
 * Também valida que todas as células são 0 ou 1.
 * Código de saída: 0 = ok, 1 = algum arquivo inválido.
 */
#define _FILE_OFFSET_BITS 64
#include "grid_io.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHUNK (1u << 20)

static int process(const char *path, int show)
{
    int err;
    int32_t w, h;
    FILE *f = grid_open_read(path, &w, &h, &err);
    if (!f) {
        fprintf(stderr, "%s: %s\n", path, grid_strerror(err));
        return 1;
    }

    static uint8_t buf[CHUNK];
    uint64_t sum = GRID_CHECKSUM_INIT, pop = 0;
    size_t left = grid_cells(w, h);
    uint8_t bad = 0;
    int draw = show && w <= 200 && h <= 200;
    long col = 0;

    while (left > 0) {
        size_t want = left < CHUNK ? left : CHUNK;
        if (fread(buf, 1, want, f) != want) {
            fprintf(stderr, "%s: %s\n", path, grid_strerror(GRID_ERR_IO));
            fclose(f);
            return 1;
        }
        sum = grid_checksum_update(sum, buf, want);
        for (size_t i = 0; i < want; i++) {
            pop += buf[i];
            bad |= buf[i];
        }
        if (draw) {
            for (size_t i = 0; i < want; i++) {
                putchar(buf[i] ? '#' : '.');
                if (++col == w) { putchar('\n'); col = 0; }
            }
        }
        left -= want;
    }
    fclose(f);

    if (bad & ~1u) {
        fprintf(stderr, "%s: %s\n", path, grid_strerror(GRID_ERR_VALUE));
        return 1;
    }
    printf("%016" PRIx64 "  %dx%d  pop=%" PRIu64 "  %s\n", sum, w, h, pop, path);
    return 0;
}

int main(int argc, char **argv)
{
    int show = 0, status = 0, first = 1;
    if (argc > 1 && strcmp(argv[1], "-s") == 0) { show = 1; first = 2; }
    if (first >= argc) {
        fprintf(stderr, "uso: %s [-s] arquivo.bin [...]\n", argv[0]);
        return 2;
    }
    for (int i = first; i < argc; i++)
        status |= process(argv[i], show);
    return status;
}
