/*
 * grid_io.c — Implementação do I/O comum do formato grid.bin.
 * Veja include/grid_io.h para a especificação do formato.
 */
#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L

#include "grid_io.h"

#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

const char *grid_strerror(int err)
{
    switch (err) {
    case GRID_OK:         return "sucesso";
    case GRID_ERR_OPEN:   return "nao foi possivel abrir o arquivo";
    case GRID_ERR_IO:     return "erro de leitura/escrita";
    case GRID_ERR_HEADER: return "cabecalho invalido (dimensoes fora do intervalo)";
    case GRID_ERR_SIZE:   return "tamanho do arquivo nao corresponde ao cabecalho";
    case GRID_ERR_VALUE:  return "celula com valor diferente de 0 ou 1";
    case GRID_ERR_NOMEM:  return "memoria insuficiente";
    case GRID_ERR_RANGE:  return "faixa de linhas fora da grade";
    default:              return "erro desconhecido";
    }
}

/* ---- inteiros little-endian independentes da arquitetura ---- */

static void put_le32(uint8_t *p, int32_t v)
{
    uint32_t u = (uint32_t)v;
    p[0] = (uint8_t)(u);
    p[1] = (uint8_t)(u >> 8);
    p[2] = (uint8_t)(u >> 16);
    p[3] = (uint8_t)(u >> 24);
}

static int32_t get_le32(const uint8_t *p)
{
    uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                 ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return (int32_t)u;
}

static int dims_ok(int32_t w, int32_t h)
{
    return w > 0 && h > 0 && w <= GRID_MAX_DIM && h <= GRID_MAX_DIM;
}

static int values_ok(const uint8_t *c, size_t n)
{
    uint8_t acc = 0;
    for (size_t i = 0; i < n; i++)
        acc |= c[i];
    return (acc & ~1u) == 0;
}

FILE *grid_open_read(const char *path, int32_t *width, int32_t *height, int *err)
{
    int dummy;
    if (!err) err = &dummy;

    FILE *f = fopen(path, "rb");
    if (!f) { *err = GRID_ERR_OPEN; return NULL; }

    uint8_t hdr[GRID_HEADER_BYTES];
    if (fread(hdr, 1, sizeof hdr, f) != sizeof hdr) {
        fclose(f); *err = GRID_ERR_HEADER; return NULL;
    }
    int32_t w = get_le32(hdr), h = get_le32(hdr + 4);
    if (!dims_ok(w, h)) { fclose(f); *err = GRID_ERR_HEADER; return NULL; }

    /* confere o tamanho do arquivo */
    if (fseeko(f, 0, SEEK_END) != 0) { fclose(f); *err = GRID_ERR_IO; return NULL; }
    off_t size = ftello(f);
    if (size != (off_t)grid_row_offset(w, h)) {
        fclose(f); *err = GRID_ERR_SIZE; return NULL;
    }
    if (fseeko(f, GRID_HEADER_BYTES, SEEK_SET) != 0) {
        fclose(f); *err = GRID_ERR_IO; return NULL;
    }

    *width = w;
    *height = h;
    *err = GRID_OK;
    return f;
}

FILE *grid_open_write(const char *path, int32_t width, int32_t height, int *err)
{
    int dummy;
    if (!err) err = &dummy;
    if (!dims_ok(width, height)) { *err = GRID_ERR_HEADER; return NULL; }

    FILE *f = fopen(path, "wb");
    if (!f) { *err = GRID_ERR_OPEN; return NULL; }

    uint8_t hdr[GRID_HEADER_BYTES];
    put_le32(hdr, width);
    put_le32(hdr + 4, height);
    if (fwrite(hdr, 1, sizeof hdr, f) != sizeof hdr) {
        fclose(f); *err = GRID_ERR_IO; return NULL;
    }
    *err = GRID_OK;
    return f;
}

int grid_read_header(const char *path, int32_t *width, int32_t *height)
{
    int err;
    FILE *f = grid_open_read(path, width, height, &err);
    if (f) fclose(f);
    return err;
}

int grid_read(const char *path, int32_t *width, int32_t *height, uint8_t **cells)
{
    int err;
    int32_t w, h;
    *cells = NULL;

    FILE *f = grid_open_read(path, &w, &h, &err);
    if (!f) return err;

    size_t n = grid_cells(w, h);
    uint8_t *buf = (uint8_t *)malloc(n);
    if (!buf) { fclose(f); return GRID_ERR_NOMEM; }

    if (fread(buf, 1, n, f) != n) { free(buf); fclose(f); return GRID_ERR_IO; }
    fclose(f);

    if (!values_ok(buf, n)) { free(buf); return GRID_ERR_VALUE; }

    *width = w;
    *height = h;
    *cells = buf;
    return GRID_OK;
}

int grid_write(const char *path, int32_t width, int32_t height, const uint8_t *cells)
{
    int err;
    FILE *f = grid_open_write(path, width, height, &err);
    if (!f) return err;

    size_t n = grid_cells(width, height);
    if (fwrite(cells, 1, n, f) != n) { fclose(f); return GRID_ERR_IO; }
    if (fclose(f) != 0) return GRID_ERR_IO;
    return GRID_OK;
}

int grid_read_rows(const char *path, int64_t row0, int64_t nrows, uint8_t *dst)
{
    int err;
    int32_t w, h;
    FILE *f = grid_open_read(path, &w, &h, &err);
    if (!f) return err;

    if (row0 < 0 || nrows < 0 || row0 + nrows > h) { fclose(f); return GRID_ERR_RANGE; }

    size_t n = (size_t)nrows * (size_t)w;
    if (fseeko(f, (off_t)grid_row_offset(w, row0), SEEK_SET) != 0 ||
        fread(dst, 1, n, f) != n) {
        fclose(f);
        return GRID_ERR_IO;
    }
    fclose(f);
    return values_ok(dst, n) ? GRID_OK : GRID_ERR_VALUE;
}

uint64_t grid_checksum_update(uint64_t h, const uint8_t *data, size_t n)
{
    const uint64_t prime = 0x100000001b3ULL;   /* FNV-1a 64: prime */
    for (size_t i = 0; i < n; i++) {
        h ^= data[i];
        h *= prime;
    }
    return h;
}

uint64_t grid_population(const uint8_t *cells, size_t n)
{
    uint64_t pop = 0;
    for (size_t i = 0; i < n; i++)
        pop += cells[i];
    return pop;
}
