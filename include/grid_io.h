/*
 * grid_io.h — Header comum de I/O do projeto Jogo da Vida (IMD1116).
 *
 * Formato do arquivo grid.bin (little-endian), usado por TODAS as versões
 * (sequencial, MPI+OpenMP, OpenMP-GPU e CUDA):
 *
 *     offset 0 : int32_t width    (N, número de colunas)
 *     offset 4 : int32_t height   (número de linhas)
 *     offset 8 : uint8_t cells[height][width]   0 = morta, 1 = viva
 *                (ordem de linha / row-major, sem padding)
 *
 * A linha r começa no byte  GRID_HEADER_BYTES + r * width  (grid_row_offset),
 * o que permite que cada processo MPI leia só a sua faixa com MPI_File_read_at.
 *
 * Checksum oficial: FNV-1a de 64 bits sobre os bytes das células (sem o
 * cabeçalho), na ordem do arquivo. Duas grades são consideradas iguais quando
 * têm as mesmas dimensões e o mesmo checksum (ou, de forma exata, quando o
 * gridcmp não encontra diferenças).
 *
 * Pode ser incluído em C, C++ e CUDA (nvcc).
 */
#ifndef GRID_IO_H
#define GRID_IO_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GRID_HEADER_BYTES 8
#define GRID_MAX_DIM      (1 << 20)   /* limite de sanidade por dimensão */

/* Códigos de erro (valores negativos); 0 = sucesso. */
enum {
    GRID_OK          =  0,
    GRID_ERR_OPEN    = -1,  /* não foi possível abrir o arquivo            */
    GRID_ERR_IO      = -2,  /* erro de leitura/escrita                     */
    GRID_ERR_HEADER  = -3,  /* dimensões inválidas no cabeçalho            */
    GRID_ERR_SIZE    = -4,  /* tamanho do arquivo não bate com o cabeçalho */
    GRID_ERR_VALUE   = -5,  /* célula com valor diferente de 0 ou 1        */
    GRID_ERR_NOMEM   = -6,  /* falha de alocação                           */
    GRID_ERR_RANGE   = -7   /* faixa de linhas fora da grade               */
};

/* Mensagem legível para um código de erro. */
const char *grid_strerror(int err);

/* ---------- Posição no arquivo ---------- */

/* Deslocamento em bytes (no arquivo) do início da linha `row`. */
static inline int64_t grid_row_offset(int32_t width, int64_t row)
{
    return (int64_t)GRID_HEADER_BYTES + row * (int64_t)width;
}

/* Número total de células (cuidado: pode passar de 2^31). */
static inline size_t grid_cells(int32_t width, int32_t height)
{
    return (size_t)width * (size_t)height;
}

/* ---------- Leitura / escrita completas ---------- */

/* Lê o arquivo inteiro. Aloca *cells com malloc (o chamador dá free).
 * Valida dimensões, tamanho do arquivo e que todas as células são 0/1. */
int grid_read(const char *path, int32_t *width, int32_t *height, uint8_t **cells);

/* Escreve a grade inteira (cabeçalho + células). */
int grid_write(const char *path, int32_t width, int32_t height, const uint8_t *cells);

/* Lê só o cabeçalho (e confere se o tamanho do arquivo é consistente). */
int grid_read_header(const char *path, int32_t *width, int32_t *height);

/* Lê `nrows` linhas a partir da linha global `row0` para `dst`
 * (dst deve ter nrows*width bytes). Útil para ler uma faixa sem MPI-IO,
 * ou direto para dentro de um buffer com halo: dst = buf + width. */
int grid_read_rows(const char *path, int64_t row0, int64_t nrows, uint8_t *dst);

/* ---------- Acesso em streaming (para grades de GiB) ---------- */

/* Abre para leitura, valida o cabeçalho e o tamanho, e deixa o FILE*
 * posicionado no início das células. Retorna NULL em erro (*err recebe o código). */
FILE *grid_open_read(const char *path, int32_t *width, int32_t *height, int *err);

/* Cria o arquivo e escreve o cabeçalho; o chamador escreve width*height bytes
 * de células e fecha com fclose. Retorna NULL em erro. */
FILE *grid_open_write(const char *path, int32_t width, int32_t height, int *err);

/* ---------- Checksum e população ---------- */

#define GRID_CHECKSUM_INIT 0xcbf29ce484222325ULL   /* FNV-1a 64: offset basis */

/* Atualiza o checksum com mais `n` bytes (permite calcular por blocos/faixas,
 * desde que os blocos sejam processados na ordem do arquivo). */
uint64_t grid_checksum_update(uint64_t h, const uint8_t *data, size_t n);

/* Checksum de um vetor completo de células. */
static inline uint64_t grid_checksum(const uint8_t *cells, size_t n)
{
    return grid_checksum_update(GRID_CHECKSUM_INIT, cells, n);
}

/* Número de células vivas. */
uint64_t grid_population(const uint8_t *cells, size_t n);

/* ---------- Particionamento em faixas (MPI) ---------- */

/* Divide `height` linhas entre `nprocs` ranks; o resto vai para os primeiros
 * ranks (diferença máxima de 1 linha), como definido na proposta.
 * Retorna em *rows o número de linhas do rank e em *row0 a 1ª linha global. */
static inline void grid_partition(int32_t height, int nprocs, int rank,
                                  int32_t *rows, int32_t *row0)
{
    int32_t base = height / nprocs;
    int32_t rest = height % nprocs;
    *rows = base + (rank < rest ? 1 : 0);
    *row0 = rank * base + (rank < rest ? rank : rest);
}

#ifdef __cplusplus
}
#endif

#endif /* GRID_IO_H */
