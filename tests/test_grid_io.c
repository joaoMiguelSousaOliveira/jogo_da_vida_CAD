/*
 * test_grid_io — testes unitários do header comum de I/O (grid_io.h).
 * Uso: test_grid_io <diretorio-temporario>
 */
#define _FILE_OFFSET_BITS 64
#include "grid_io.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
#define CHECK(cond) do { \
    if (!(cond)) { fprintf(stderr, "FALHOU %s:%d: %s\n", __FILE__, __LINE__, #cond); failures++; } \
} while (0)

static char path_buf[4096];
static const char *tmp(const char *dir, const char *name)
{
    snprintf(path_buf, sizeof path_buf, "%s/%s", dir, name);
    return path_buf;
}

static void write_raw(const char *path, const void *data, size_t n)
{
    FILE *f = fopen(path, "wb");
    fwrite(data, 1, n, f);
    fclose(f);
}

int main(int argc, char **argv)
{
    const char *dir = argc > 1 ? argv[1] : ".";

    /* ---- ida e volta com grade retangular (largura != altura) ---- */
    const int32_t W = 7, H = 5;
    uint8_t cells[7 * 5];
    for (int i = 0; i < W * H; i++) cells[i] = (uint8_t)((i * 7 + 3) % 5 == 0);

    const char *p = tmp(dir, "rt.bin");
    CHECK(grid_write(p, W, H, cells) == GRID_OK);

    int32_t w, h;
    uint8_t *back = NULL;
    CHECK(grid_read(p, &w, &h, &back) == GRID_OK);
    CHECK(w == W && h == H);
    CHECK(back && memcmp(back, cells, sizeof cells) == 0);
    free(back);

    /* cabeçalho little-endian nos 8 primeiros bytes */
    FILE *f = fopen(p, "rb");
    uint8_t hdr[8];
    CHECK(fread(hdr, 1, 8, f) == 8);
    fclose(f);
    CHECK(hdr[0] == 7 && hdr[1] == 0 && hdr[2] == 0 && hdr[3] == 0);
    CHECK(hdr[4] == 5 && hdr[5] == 0 && hdr[6] == 0 && hdr[7] == 0);

    CHECK(grid_read_header(p, &w, &h) == GRID_OK && w == W && h == H);

    /* ---- leitura de faixa de linhas ---- */
    uint8_t rows[2 * 7];
    CHECK(grid_read_rows(p, 2, 2, rows) == GRID_OK);
    CHECK(memcmp(rows, cells + 2 * W, sizeof rows) == 0);
    CHECK(grid_read_rows(p, 4, 2, rows) == GRID_ERR_RANGE);
    CHECK(grid_row_offset(W, 3) == 8 + 3 * 7);

    /* ---- arquivos inválidos ---- */
    CHECK(grid_read(tmp(dir, "nao_existe.bin"), &w, &h, &back) == GRID_ERR_OPEN);

    uint8_t trunc[8 + 10] = {7, 0, 0, 0, 5, 0, 0, 0};
    write_raw(tmp(dir, "trunc.bin"), trunc, sizeof trunc);
    CHECK(grid_read(tmp(dir, "trunc.bin"), &w, &h, &back) == GRID_ERR_SIZE);

    uint8_t neg[8] = {0xff, 0xff, 0xff, 0xff, 1, 0, 0, 0};
    write_raw(tmp(dir, "neg.bin"), neg, sizeof neg);
    CHECK(grid_read(tmp(dir, "neg.bin"), &w, &h, &back) == GRID_ERR_HEADER);

    uint8_t badval[8 + 4] = {2, 0, 0, 0, 2, 0, 0, 0, 0, 1, 2, 0};
    write_raw(tmp(dir, "badval.bin"), badval, sizeof badval);
    CHECK(grid_read(tmp(dir, "badval.bin"), &w, &h, &back) == GRID_ERR_VALUE);
    CHECK(back == NULL);

    /* ---- checksum FNV-1a 64 (vetores de referência) ---- */
    CHECK(grid_checksum(NULL, 0) == 0xcbf29ce484222325ULL);
    CHECK(grid_checksum((const uint8_t *)"a", 1) == 0xaf63dc4c8601ec8cULL);
    /* incremental == de uma vez */
    uint64_t inc = grid_checksum_update(GRID_CHECKSUM_INIT, cells, 10);
    inc = grid_checksum_update(inc, cells + 10, sizeof cells - 10);
    CHECK(inc == grid_checksum(cells, sizeof cells));

    uint64_t pop = 0;
    for (size_t i = 0; i < sizeof cells; i++) pop += cells[i];
    CHECK(grid_population(cells, sizeof cells) == pop);

    /* ---- particionamento: cobre todas as linhas, sem sobreposição ---- */
    for (int32_t n = 1; n <= 50; n++) {
        for (int P = 1; P <= 9; P++) {
            int32_t expected_row0 = 0, minr = n, maxr = 0;
            for (int r = 0; r < P; r++) {
                int32_t rows_r, row0_r;
                grid_partition(n, P, r, &rows_r, &row0_r);
                CHECK(row0_r == expected_row0);
                expected_row0 += rows_r;
                if (rows_r < minr) minr = rows_r;
                if (rows_r > maxr) maxr = rows_r;
            }
            CHECK(expected_row0 == n);
            CHECK(maxr - minr <= 1);
        }
    }

    if (failures) {
        fprintf(stderr, "test_grid_io: %d falha(s)\n", failures);
        return 1;
    }
    printf("test_grid_io: ok\n");
    return 0;
}
