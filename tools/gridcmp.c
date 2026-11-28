/*
 * gridcmp — comparação bit a bit de dois arquivos grid.bin.
 *
 * Uso:  gridcmp [-q] [-n max] referencia.bin teste.bin
 *
 *   -q      silencioso: só o código de saída
 *   -n max  quantas diferenças listar (padrão 10)
 *
 * Compara dimensões e todas as células. Para cada diferença listada mostra
 * (linha, coluna) e os valores nos dois arquivos; no fim mostra o total de
 * células diferentes, a primeira/última linha afetada e os checksums.
 * Lê em blocos, então funciona para grades de vários GiB.
 *
 * Código de saída: 0 = idênticos, 1 = diferentes, 2 = erro de uso/leitura.
 */
#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L
#include "grid_io.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHUNK (1u << 20)

int main(int argc, char **argv)
{
    int quiet = 0, opt;
    long max_list = 10;
    while ((opt = getopt(argc, argv, "qn:h")) != -1) {
        switch (opt) {
        case 'q': quiet = 1; break;
        case 'n': max_list = strtol(optarg, NULL, 10); break;
        default:
            fprintf(stderr, "uso: %s [-q] [-n max] referencia.bin teste.bin\n", argv[0]);
            return 2;
        }
    }
    if (argc - optind != 2) {
        fprintf(stderr, "uso: %s [-q] [-n max] referencia.bin teste.bin\n", argv[0]);
        return 2;
    }
    const char *pa = argv[optind], *pb = argv[optind + 1];

    int err;
    int32_t wa, ha, wb, hb;
    FILE *fa = grid_open_read(pa, &wa, &ha, &err);
    if (!fa) { fprintf(stderr, "%s: %s\n", pa, grid_strerror(err)); return 2; }
    FILE *fb = grid_open_read(pb, &wb, &hb, &err);
    if (!fb) { fprintf(stderr, "%s: %s\n", pb, grid_strerror(err)); return 2; }

    if (wa != wb || ha != hb) {
        if (!quiet)
            printf("DIFERENTES: dimensoes %dx%d (%s) vs %dx%d (%s)\n",
                   wa, ha, pa, wb, hb, pb);
        return 1;
    }

    uint8_t *ba = malloc(CHUNK), *bb = malloc(CHUNK);
    if (!ba || !bb) { fprintf(stderr, "memoria insuficiente\n"); return 2; }

    size_t total = grid_cells(wa, ha), pos = 0;
    uint64_t ndiff = 0, sa = GRID_CHECKSUM_INIT, sb = GRID_CHECKSUM_INIT;
    int64_t first_row = -1, last_row = -1;

    while (pos < total) {
        size_t want = total - pos < CHUNK ? total - pos : CHUNK;
        if (fread(ba, 1, want, fa) != want || fread(bb, 1, want, fb) != want) {
            fprintf(stderr, "%s\n", grid_strerror(GRID_ERR_IO));
            return 2;
        }
        sa = grid_checksum_update(sa, ba, want);
        sb = grid_checksum_update(sb, bb, want);
        if (memcmp(ba, bb, want) != 0) {
            for (size_t i = 0; i < want; i++) {
                if (ba[i] == bb[i]) continue;
                size_t idx = pos + i;
                int64_t r = (int64_t)(idx / (size_t)wa), c = (int64_t)(idx % (size_t)wa);
                if (first_row < 0) first_row = r;
                last_row = r;
                if (!quiet && (long)ndiff < max_list)
                    printf("  (linha %" PRId64 ", coluna %" PRId64 "): %u vs %u\n",
                           r, c, ba[i], bb[i]);
                ndiff++;
            }
        }
        pos += want;
    }
    fclose(fa);
    fclose(fb);
    free(ba);
    free(bb);

    if (!quiet) {
        if (ndiff == 0) {
            printf("IDENTICOS: %dx%d, checksum %016" PRIx64 "\n", wa, ha, sa);
        } else {
            printf("DIFERENTES: %" PRIu64 " celulas de %zu (linhas %" PRId64 " a %" PRId64 ")\n",
                   ndiff, total, first_row, last_row);
            printf("  checksum %016" PRIx64 "  %s\n", sa, pa);
            printf("  checksum %016" PRIx64 "  %s\n", sb, pb);
        }
    }
    return ndiff == 0 ? 0 : 1;
}
