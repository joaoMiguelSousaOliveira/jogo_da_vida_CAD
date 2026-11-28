/*
 * rle2grid — converte um padrão no formato RLE (LifeWiki / Golly) para grid.bin.
 *
 * Uso:  rle2grid [-g LxA] [-p x,y] [-m margem] entrada.rle saida.bin
 *
 *   -g LxA     tamanho da grade (largura x altura). Padrão: tamanho do padrão
 *              mais a margem em cada lado.
 *   -p x,y     coluna/linha onde fica o canto superior esquerdo do padrão.
 *              Padrão: padrão centralizado na grade.
 *   -m margem  margem de células mortas usada quando -g não é dado (padrão 0).
 *
 * Formato RLE suportado:
 *   - linhas começando com '#' são comentários (#N, #C, #O, ...)
 *   - cabeçalho "x = L, y = A[, rule = B3/S23]"
 *   - corpo: [contagem]tag, com tag 'b' (ou '.') = morta, 'o' = viva,
 *     '$' = fim de linha, '!' = fim do padrão. Espaços e quebras de linha são
 *     ignorados. Outras letras (padrões multiestado) são rejeitadas.
 * Um aviso é emitido se a regra não for B3/S23 (o projeto só simula B3/S23).
 */
#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L
#include "grid_io.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void usage(const char *prog)
{
    fprintf(stderr, "uso: %s [-g LxA] [-p x,y] [-m margem] entrada.rle saida.bin\n", prog);
    exit(2);
}

static char *read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    size_t cap = 1 << 16, n = 0;
    char *buf = malloc(cap + 1);
    size_t r;
    while (buf && (r = fread(buf + n, 1, cap - n, f)) > 0) {
        n += r;
        if (n == cap) {
            cap *= 2;
            char *nb = realloc(buf, cap + 1);
            if (!nb) { free(buf); buf = NULL; }
            buf = nb;
        }
    }
    fclose(f);
    if (buf) { buf[n] = '\0'; *len = n; }
    return buf;
}

/* Normaliza a regra para comparação: maiúsculas, sem espaços. */
static int rule_is_life(const char *r)
{
    char norm[64];
    size_t k = 0;
    for (; *r && *r != '\n' && *r != '\r' && *r != ',' && k + 1 < sizeof norm; r++)
        if (!isspace((unsigned char)*r)) norm[k++] = (char)toupper((unsigned char)*r);
    norm[k] = '\0';
    return strcmp(norm, "B3/S23") == 0 || strcmp(norm, "23/3") == 0 ||
           strcmp(norm, "S23/B3") == 0;
}

int main(int argc, char **argv)
{
    long gw = 0, gh = 0, px = -1, py = -1, margin = 0;
    int opt;
    while ((opt = getopt(argc, argv, "g:p:m:h")) != -1) {
        switch (opt) {
        case 'g':
            if (sscanf(optarg, "%ldx%ld", &gw, &gh) != 2) usage(argv[0]);
            break;
        case 'p':
            if (sscanf(optarg, "%ld,%ld", &px, &py) != 2) usage(argv[0]);
            break;
        case 'm': margin = strtol(optarg, NULL, 10); break;
        default: usage(argv[0]);
        }
    }
    if (argc - optind != 2) usage(argv[0]);
    const char *in = argv[optind], *out = argv[optind + 1];

    size_t len;
    char *text = read_file(in, &len);
    if (!text) { perror(in); return 1; }

    /* --- cabeçalho --- */
    long pw = -1, ph = -1;
    char *p = text;
    while (*p) {
        char *eol = strchr(p, '\n');
        if (*p == '#' || *p == '\r' || *p == '\n') {
            if (!eol) { p += strlen(p); break; }
            p = eol + 1;
            continue;
        }
        if (*p == 'x' || *p == 'X') {
            if (sscanf(p, " %*[xX] = %ld , %*[yY] = %ld", &pw, &ph) != 2) {
                fprintf(stderr, "%s: cabecalho RLE invalido\n", in);
                return 1;
            }
            char *rule = strstr(p, "rule");
            if (rule && (!eol || rule < eol)) {
                rule = strchr(rule, '=');
                if (rule && !rule_is_life(rule + 1))
                    fprintf(stderr, "%s: aviso: regra diferente de B3/S23\n", in);
            }
            p = eol ? eol + 1 : p + strlen(p);
        }
        break;
    }
    if (pw <= 0 || ph <= 0) {
        fprintf(stderr, "%s: cabecalho 'x = ..., y = ...' nao encontrado\n", in);
        return 1;
    }

    /* --- geometria da grade --- */
    if (gw == 0) { gw = pw + 2 * margin; gh = ph + 2 * margin; }
    if (px < 0) { px = (gw - pw) / 2; py = (gh - ph) / 2; }
    if (gw <= 0 || gh <= 0 || gw > GRID_MAX_DIM || gh > GRID_MAX_DIM) {
        fprintf(stderr, "tamanho de grade invalido: %ldx%ld\n", gw, gh);
        return 1;
    }
    if (px < 0 || py < 0 || px + pw > gw || py + ph > gh) {
        fprintf(stderr, "padrao %ldx%ld na posicao (%ld,%ld) nao cabe na grade %ldx%ld\n",
                pw, ph, px, py, gw, gh);
        return 1;
    }

    uint8_t *cells = calloc(grid_cells((int32_t)gw, (int32_t)gh), 1);
    if (!cells) { fprintf(stderr, "memoria insuficiente\n"); return 1; }

    /* --- corpo --- */
    long x = 0, y = 0, count = 0;
    int done = 0;
    for (; *p && !done; p++) {
        char c = *p;
        if (c == '#') {                       /* comentário no meio do corpo */
            while (*p && *p != '\n') p++;
            if (!*p) break;
            continue;
        }
        if (isspace((unsigned char)c)) continue;
        if (isdigit((unsigned char)c)) {
            count = count * 10 + (c - '0');
            continue;
        }
        long run = count ? count : 1;
        count = 0;
        if (c == '!') {
            done = 1;
        } else if (c == '$') {
            y += run;
            x = 0;
        } else if (c == 'b' || c == '.') {
            x += run;
        } else if (c == 'o') {
            if (y >= ph || x + run > pw) {
                fprintf(stderr, "%s: celulas fora do retangulo %ldx%ld declarado\n",
                        in, pw, ph);
                return 1;
            }
            memset(cells + (size_t)(py + y) * gw + (px + x), 1, (size_t)run);
            x += run;
        } else {
            fprintf(stderr, "%s: caractere inesperado '%c'\n", in, c);
            return 1;
        }
    }
    if (!done)
        fprintf(stderr, "%s: aviso: '!' final ausente\n", in);

    size_t n = grid_cells((int32_t)gw, (int32_t)gh);
    int err = grid_write(out, (int32_t)gw, (int32_t)gh, cells);
    if (err) { fprintf(stderr, "%s: %s\n", out, grid_strerror(err)); return 1; }

    fprintf(stderr, "%s: padrao %ldx%ld em (%ld,%ld), grade %ldx%ld, populacao %llu\n",
            out, pw, ph, px, py, gw, gh, (unsigned long long)grid_population(cells, n));
    free(cells);
    free(text);
    return 0;
}
