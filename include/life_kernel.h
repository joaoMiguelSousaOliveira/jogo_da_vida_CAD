/*
 * life_kernel.h — núcleo de cálculo do Jogo da Vida (B3/S23, Moore) para as
 * versões de CPU. Hoje é usado pela sequencial (life_seq); a versão MPI+OpenMP,
 * ainda a implementar, deve usar esta mesma função. A ideia é ter uma fonte
 * única do stencil: assim a comparação entre versões mede o paralelismo, e não
 * diferenças de kernel.
 *
 * A unidade de trabalho é UMA LINHA de saída, calculada a partir das três
 * linhas de entrada que a cercam (acima, atual, abaixo). Quem chama decide de
 * onde vêm essas linhas:
 *   - versão sequencial: linhas da própria grade, com wrap toroidal em i;
 *   - MPI: linhas locais mais as linhas fantasma (halo) recebidas dos vizinhos;
 *   - OpenMP: `#pragma omp parallel for` sobre i chamando life_row().
 * A fronteira toroidal em j (colunas) é resolvida aqui dentro.
 *
 * Decisões de desempenho (medidas, ver README "Versão sequencial"):
 *   - Interior (colunas 1..w-2) sem nenhum desvio no laço: o wrap só é tratado
 *     nas colunas 0 e w-1. Sem desvios o compilador consegue vetorizar.
 *   - A soma dos 8 vizinhos é acumulada em uint8_t (o máximo é 8). Somar em
 *     int também vetoriza, mas ocupa lanes de 32 bits e processa 4x menos
 *     células por instrução (~5x mais lento nas medições).
 *   - Regra B3/S23 sem desvio: (n == 3) | (vivo & (n == 2)).
 *   - Ponteiros restrict: `out` nunca se sobrepõe às entradas. As três linhas
 *     de entrada PODEM ser a mesma (h == 1) ou repetir (h == 2) porque são só
 *     lidas, e restrict só proíbe aliasing com objetos que são modificados.
 *
 * Requisitos: w >= 1; `out` distinto de up/cur/down (não calcula in-place).
 * Larguras 1 e 2 funcionam sem caso especial: o laço do interior não executa e
 * as duas bordas passam por life_cell_wrap (para w == 1 a segunda escrita repete
 * a primeira). Nelas os vizinhos esquerdo/direito coincidem entre si ou com a
 * própria célula, que é a semântica correta do toro.
 */
#ifndef LIFE_KERNEL_H
#define LIFE_KERNEL_H

#include <stdint.h>

#ifdef __cplusplus
#define LIFE_RESTRICT __restrict__
#else
#define LIFE_RESTRICT restrict
#endif

/* Regra B3/S23 a partir do número de vizinhos vivos e do estado atual. */
static inline uint8_t life_rule(uint8_t n, uint8_t alive)
{
    return (uint8_t)((n == 3) | (alive & (n == 2)));
}

/* Célula com wrap por coluna: usada nas bordas (colunas 0 e w-1), onde os
 * vizinhos esquerdo/direito dão a volta na linha. */
static inline uint8_t life_cell_wrap(const uint8_t *up, const uint8_t *cur,
                                     const uint8_t *dn, int32_t w, int32_t j)
{
    int32_t l = (j == 0) ? w - 1 : j - 1;
    int32_t r = (j + 1 == w) ? 0 : j + 1;
    uint8_t n = (uint8_t)(up[l] + up[j] + up[r] + cur[l] + cur[r] +
                          dn[l] + dn[j] + dn[r]);
    return life_rule(n, cur[j]);
}

/* Calcula a linha de saída `out` (w bytes) a partir de up, cur e dn. */
static inline void life_row(const uint8_t *LIFE_RESTRICT up,
                            const uint8_t *LIFE_RESTRICT cur,
                            const uint8_t *LIFE_RESTRICT dn,
                            uint8_t *LIFE_RESTRICT out, int32_t w)
{
    out[0] = life_cell_wrap(up, cur, dn, w, 0);

    /* Interior: sem wrap e sem desvios -> vetorizável. */
    for (int32_t j = 1; j < w - 1; j++) {
        uint8_t n = (uint8_t)(up[j - 1] + up[j] + up[j + 1] +
                              cur[j - 1] + cur[j + 1] +
                              dn[j - 1] + dn[j] + dn[j + 1]);
        out[j] = life_rule(n, cur[j]);
    }

    out[w - 1] = life_cell_wrap(up, cur, dn, w, w - 1);
}

#endif /* LIFE_KERNEL_H */
