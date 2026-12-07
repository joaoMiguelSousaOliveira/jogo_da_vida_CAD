/*
 * test_life_kernel — teste unitário de life_row() (include/life_kernel.h).
 *
 * Roda com as flags de PRODUÇÃO (-O3, laço vetorizado), de propósito: o gcc
 * não vetoriza com -fsanitize, então o ASan/UBSan não exercem o código que de
 * fato é medido. Em vez disso, cada linha vive num buffer cujo vizinho
 * imediato (depois do último byte, ou antes do primeiro) é uma página
 * PROT_NONE: qualquer leitura ou escrita fora de [0, w) derruba o teste com
 * SIGSEGV, mesmo que não altere a saída.
 *
 * Cobertura:
 *   - TODAS as larguras de 1 a MAX_W (inclui encaixes exatos e restos de vetores
 *     de 16, 32 e 64 bytes: o laço vetorizado roda w-2 iterações);
 *   - linha de saída colada no fim e no início da página de guarda;
 *   - linhas distintas, up == dn (altura 2) e up == cur == dn (altura 1);
 *   - resultado comparado com uma referência escalar com módulo explícito.
 *
 * Uso: bin/test_life_kernel      (código de saída 0 = tudo ok)
 */
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "life_kernel.h"

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

#define MAX_W 520

static volatile int cur_w = 0;
static volatile int cur_place = 0;
static volatile int cur_alias = 0;

static void on_segv(int sig)
{
    (void)sig;
    char msg[96];
    int n = snprintf(msg, sizeof msg,
                     "\nFALHA: acesso fora dos limites (w=%d, colado no %s, alias=%d)\n",
                     cur_w, cur_place ? "inicio" : "fim", cur_alias);
    if (n > 0) {
        ssize_t r = write(2, msg, (size_t)n);
        (void)r;
    }
    _exit(2);
}

/* Buffer de n bytes com página PROT_NONE logo depois (at_start = 0) ou logo
 * antes (at_start = 1) dos n bytes. */
struct gbuf {
    uint8_t *p;      /* os n bytes utilizáveis */
    uint8_t *base;   /* início do mapeamento (para munmap) */
    size_t len;
};

static struct gbuf guarded(size_t n, int at_start)
{
    size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    size_t body = ((n + pg - 1) / pg) * pg;
    if (body == 0)
        body = pg;
    uint8_t *base = mmap(NULL, body + 2 * pg, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) {
        perror("mmap");
        exit(1);
    }
    if (mprotect(base, pg, PROT_NONE) || mprotect(base + pg + body, pg, PROT_NONE)) {
        perror("mprotect");
        exit(1);
    }
    struct gbuf g = { at_start ? base + pg : base + pg + body - n, base, body + 2 * pg };
    return g;
}

static void gfree(struct gbuf g)
{
    munmap(g.base, g.len);
}

static uint32_t rng_state;
static uint8_t rnd_cell(void)
{
    rng_state = rng_state * 1664525u + 1013904223u;
    return (uint8_t)(((rng_state >> 16) % 100) < 40);   /* densidade ~0,4 */
}

/* Referência escalar, módulo explícito, sem nenhuma otimização. */
static uint8_t ref_cell(const uint8_t *up, const uint8_t *cu, const uint8_t *dn,
                        int w, int j)
{
    int l = (j + w - 1) % w, r = (j + 1) % w;
    int n = up[l] + up[j] + up[r] + cu[l] + cu[r] + dn[l] + dn[j] + dn[r];
    return (uint8_t)((n == 3) || (cu[j] && n == 2));
}

int main(void)
{
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_segv;
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);

    long cases = 0;
    for (int w = 1; w <= MAX_W; w++) {
        for (int place = 0; place < 2; place++) {
            for (int alias = 0; alias < 3; alias++) {
                cur_w = w; cur_place = place; cur_alias = alias;

                struct gbuf ga = guarded((size_t)w, place), gb = guarded((size_t)w, place);
                struct gbuf gc = guarded((size_t)w, place), go = guarded((size_t)w, place);
                uint8_t *a = ga.p, *b = gb.p, *c = gc.p, *out = go.p;

                rng_state = (uint32_t)(w * 7919 + place * 131 + alias * 17 + 1);
                for (int j = 0; j < w; j++) {
                    a[j] = rnd_cell();
                    b[j] = rnd_cell();
                    c[j] = rnd_cell();
                }

                /* alias 0: três linhas distintas; 1: up == dn (h = 2);
                 * 2: as três iguais (h = 1) */
                const uint8_t *up = a;
                const uint8_t *cu = (alias == 2) ? a : b;
                const uint8_t *dn = (alias == 0) ? c : a;

                life_row(up, cu, dn, out, w);

                for (int j = 0; j < w; j++) {
                    uint8_t want = ref_cell(up, cu, dn, w, j);
                    if (out[j] != want) {
                        fprintf(stderr,
                                "FALHA: w=%d j=%d alias=%d colado no %s: obtido %u, esperado %u\n",
                                w, j, alias, place ? "inicio" : "fim", out[j], want);
                        return 1;
                    }
                }
                gfree(ga); gfree(gb); gfree(gc); gfree(go);
                cases++;
            }
        }
    }
    printf("test_life_kernel: %ld casos (w = 1..%d, 2 posicoes de guarda, 3 aliasings) ok\n",
           cases, MAX_W);
    return 0;
}
