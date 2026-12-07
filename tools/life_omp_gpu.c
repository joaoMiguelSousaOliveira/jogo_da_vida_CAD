/*
 * life_omp_gpu — Jogo da Vida (B3/S23, Moore, toroidal) com OpenMP em GPU
 * (offload com `target`).
 *
 * Uso: life_omp_gpu entrada.bin saida.bin geracoes
 *
 * Interface igual à das outras versões: roda exatamente <geracoes> gerações,
 * grava a grade final em <saida.bin> e imprime no stdout SOMENTE a linha
 * "checksum <FNV-1a 64 bits>". Tempos no stderr (contrato TIMING).
 *
 * Desenho:
 *   - Os dois buffers ficam RESIDENTES na GPU durante todas as gerações
 *     (omp_target_alloc + is_device_ptr, troca de ponteiros no host). A grade
 *     só atravessa o barramento duas vezes: na ida (h2d) e na volta (d2h).
 *     Sem isso o tempo medido seria quase só transferência.
 *   - Kernel: `target teams distribute parallel for` sobre as LINHAS e
 *     `simd` sobre as COLUNAS, com wrap toroidal (mesma regra da variante basic
 *     da CUDA). No gcc/nvptx, `parallel` vira warps e `simd` vira as 32 lanes
 *     de cada warp: assim cada warp percorre uma linha com acessos consecutivos
 *     (coalescidos). Na geração em que a população é pedida, a mesma passada
 *     soma as células vivas com reduction(+:pop).
 *     Medido (RTX 2060 SUPER, gcc 15, 4096², 100 ger.): `collapse(2)` sobre
 *     (i, j) levava 900 ms (divisão de 64 bits por célula para recuperar i e
 *     j, e só 1 lane por warp); `collapse(2)` + `simd`, 875 ms; linhas x simd,
 *     155 ms; com thread_limit(256), 141 ms. num_teams maior que o padrão (1
 *     team por SM) deixou mais lento: o gcc emula os teams extras com laços.
 *   - Sem `nowait`: cada região target termina com a GPU sincronizada, então o
 *     relógio do host lido depois dela mede o trabalho já concluído.
 *
 * Sem fallback silencioso: se não houver dispositivo, ou se a região target
 * rodar no host (omp_is_initial_device() verdadeiro lá dentro), o programa
 * aborta com erro em vez de medir a CPU achando que é a GPU. Para o runtime
 * também recusar, rode com OMP_TARGET_OFFLOAD=MANDATORY.
 *
 * Variáveis de ambiente:
 *   LIFE_REDUCE_EVERY  K > 0: conta a população a cada K gerações e para se
 *                      ela zerar (a grade vazia continua vazia, então a saída
 *                      é idêntica). 0 (padrão): conta só na última geração.
 *
 * Medição (include/timing.h), relógio monotônico do host:
 *   version     omp_gpu; procs=1 threads=1
 *   h2d_ms      omp_target_memcpy da grade host -> dispositivo
 *   compute_ms  laço de gerações (inclui a contagem de população e a sua
 *               leitura de volta, `readbacks`, como na CUDA)
 *   d2h_ms      omp_target_memcpy da grade dispositivo -> host
 *   extras      device, devices, offload=gpu, reduce_every, readbacks, pop
 * Com geracoes = 0 nada vai para a GPU (a saída é a entrada): h2d, compute e
 * d2h ficam 0, mas a verificação de offload continua valendo.
 * Antes do cronômetro, as duas versões do kernel (com e sem contagem) rodam
 * uma vez: a 1ª região target paga a carga do módulo e a inicialização do
 * dispositivo, que não podem cair em compute_ms.
 */
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "grid_io.h"
#include "timing.h"

#include <omp.h>

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Inteiro >= 0 em decimal, a string inteira (rejeita "", "10x", overflow). */
static int parse_nonneg(const char *s, long *out)
{
    char *endp = NULL;
    errno = 0;
    long v = strtol(s, &endp, 10);
    if (endp == s || *endp != '\0' || errno == ERANGE || v < 0)
        return -1;
    *out = v;
    return 0;
}

/* Uma geração no dispositivo: lê src, escreve dst (ponteiros de dispositivo).
 * Com `count`, devolve a população da nova grade; senão devolve 0.
 *
 * A mesma diretiva rende muito diferente em cada compilador, então há duas formas
 * (medidas em 07/12, 100 gerações, mediana de compute_ms):
 *  - gcc (offload nvptx): linhas em `teams distribute parallel for` e colunas em
 *    `simd`, que o gcc espalha pelas 32 threads de um warp. Com collapse(2) o gcc
 *    perde esse mapeamento e fica até 11x mais lento (8192², RTX 2060 SUPER: 286 ms
 *    contra 3277 ms).
 *  - nvc (NVIDIA HPC SDK): com a forma do gcc, cada thread percorre uma linha
 *    inteira sozinha (8192², A100: 1206 ms, mais lento que a sequencial). Com
 *    `teams loop collapse(2)` o nvc distribui as células entre blocos e threads como
 *    o CUDA: 70 ms (17x). `distribute parallel for collapse(2)` dá 95 ms. */
static uint64_t step(const uint8_t *src, uint8_t *dst, int32_t w, int32_t h,
                     int dev, int count)
{
    uint64_t pop = 0;
    if (count) {
#ifdef __NVCOMPILER
#pragma omp target teams loop collapse(2) device(dev) \
        is_device_ptr(src, dst) reduction(+ : pop) map(tofrom : pop)
        for (int32_t i = 0; i < h; i++) {
            for (int32_t j = 0; j < w; j++) {
#else
#pragma omp target teams distribute parallel for thread_limit(256) device(dev) \
        is_device_ptr(src, dst) reduction(+ : pop) map(tofrom : pop)
        for (int32_t i = 0; i < h; i++) {
#pragma omp simd reduction(+ : pop)
            for (int32_t j = 0; j < w; j++) {
#endif
                const int32_t im1 = (i == 0) ? h - 1 : i - 1;
                const int32_t ip1 = (i + 1 == h) ? 0 : i + 1;
                const int32_t jm1 = (j == 0) ? w - 1 : j - 1;
                const int32_t jp1 = (j + 1 == w) ? 0 : j + 1;
                const uint8_t *r0 = src + (size_t)im1 * w;
                const uint8_t *r1 = src + (size_t)i * w;
                const uint8_t *r2 = src + (size_t)ip1 * w;
                const int n = r0[jm1] + r0[j] + r0[jp1] + r1[jm1] + r1[jp1] +
                              r2[jm1] + r2[j] + r2[jp1];
                const uint8_t next = (uint8_t)((n == 3) | (r1[j] & (n == 2)));
                dst[(size_t)i * w + j] = next;
                pop += next;
            }
        }
    } else {
#ifdef __NVCOMPILER
#pragma omp target teams loop collapse(2) device(dev) is_device_ptr(src, dst)
        for (int32_t i = 0; i < h; i++) {
            for (int32_t j = 0; j < w; j++) {
#else
#pragma omp target teams distribute parallel for thread_limit(256) device(dev) \
        is_device_ptr(src, dst)
        for (int32_t i = 0; i < h; i++) {
#pragma omp simd
            for (int32_t j = 0; j < w; j++) {
#endif
                const int32_t im1 = (i == 0) ? h - 1 : i - 1;
                const int32_t ip1 = (i + 1 == h) ? 0 : i + 1;
                const int32_t jm1 = (j == 0) ? w - 1 : j - 1;
                const int32_t jp1 = (j + 1 == w) ? 0 : j + 1;
                const uint8_t *r0 = src + (size_t)im1 * w;
                const uint8_t *r1 = src + (size_t)i * w;
                const uint8_t *r2 = src + (size_t)ip1 * w;
                const int n = r0[jm1] + r0[j] + r0[jp1] + r1[jm1] + r1[jp1] +
                              r2[jm1] + r2[j] + r2[jp1];
                dst[(size_t)i * w + j] = (uint8_t)((n == 3) | (r1[j] & (n == 2)));
            }
        }
    }
    return pop;
}

/* Resultado da simulação no dispositivo. */
struct device_run {
    double h2d_ms, compute_ms, d2h_ms;
    uint64_t pop;
    int pop_known;
    long gens_run, readbacks;
};

/* Copia `grid` para a GPU, roda as gerações com os dados residentes e traz
 * o resultado de volta para `grid`. Retorna 0 ou 1 (erro já impresso). */
static int run_on_device(uint8_t *grid, int32_t w, int32_t h, long gens,
                         long reduce_every, int dev, int host,
                         struct device_run *out)
{
    const size_t n = grid_cells(w, h);
    uint8_t *d_cur = (uint8_t *)omp_target_alloc(n, dev);
    uint8_t *d_nxt = (uint8_t *)omp_target_alloc(n, dev);
    if (!d_cur || !d_nxt) {
        fprintf(stderr, "omp_target_alloc falhou (%zu bytes x 2 no dispositivo %d)\n", n, dev);
        return 1;
    }

    /* --- host -> dispositivo --- */
    double t0 = timing_now_ms();
    if (omp_target_memcpy(d_cur, grid, n, 0, 0, dev, host)) {
        fprintf(stderr, "omp_target_memcpy host->dispositivo falhou\n");
        return 1;
    }
    out->h2d_ms = timing_now_ms() - t0;

    /* --- aquecimento: as duas versões do kernel; escrevem só em d_nxt --- */
    (void)step(d_cur, d_nxt, w, h, dev, 0);
    (void)step(d_cur, d_nxt, w, h, dev, 1);

    /* --- laço de gerações: tudo no dispositivo, troca de ponteiros --- */
    t0 = timing_now_ms();
    for (long g = 0; g < gens; g++) {
        const int last = (g == gens - 1);
        const int check = (reduce_every > 0 && ((g + 1) % reduce_every == 0));
        const uint64_t p = step(d_cur, d_nxt, w, h, dev, last || check);
        uint8_t *tmp = d_cur; d_cur = d_nxt; d_nxt = tmp;
        out->gens_run++;
        if (last || check) {
            out->pop = p;
            out->readbacks++;
            out->pop_known = 1;
            if (p == 0) break;   /* extinção: grade vazia continua vazia */
        }
    }
    out->compute_ms = timing_now_ms() - t0;

    /* --- dispositivo -> host --- */
    t0 = timing_now_ms();
    if (omp_target_memcpy(grid, d_cur, n, 0, 0, host, dev)) {
        fprintf(stderr, "omp_target_memcpy dispositivo->host falhou\n");
        return 1;
    }
    out->d2h_ms = timing_now_ms() - t0;
    omp_target_free(d_cur, dev);
    omp_target_free(d_nxt, dev);
    return 0;
}

int main(int argc, char **argv)
{
    const double t_start = timing_now_ms();

    if (argc != 4) {
        fprintf(stderr, "uso: %s entrada.bin saida.bin geracoes\n", argv[0]);
        return 2;
    }
    long gens;
    if (parse_nonneg(argv[3], &gens)) {
        fprintf(stderr, "geracoes deve ser um inteiro >= 0: '%s'\n", argv[3]);
        return 2;
    }
    long reduce_every = 0;
    const char *re = getenv("LIFE_REDUCE_EVERY");
    if (re && parse_nonneg(re, &reduce_every)) {   /* definida, mesmo vazia => válida */
        fprintf(stderr, "LIFE_REDUCE_EVERY deve ser um inteiro >= 0: '%s'\n", re);
        return 2;
    }

    /* --- dispositivo: existe, e o código roda MESMO nele --- */
    const int ndev = omp_get_num_devices();
    if (ndev < 1) {
        fprintf(stderr, "nenhum dispositivo OpenMP encontrado: o offload nao esta "
                        "disponivel (compilador sem suporte a GPU, driver ou runtime "
                        "ausente); abortando para nao medir a CPU\n");
        return 1;
    }
    const int dev = omp_get_default_device();
    const int host = omp_get_initial_device();
    int on_host = 1;
#pragma omp target device(dev) map(from : on_host)
    on_host = omp_is_initial_device();
    if (on_host) {
        fprintf(stderr, "a regiao target rodou no host (fallback do OpenMP); "
                        "abortando para nao medir a CPU como se fosse a GPU\n");
        return 1;
    }

    /* --- leitura --- */
    double t0 = timing_now_ms();
    int32_t w, h;
    uint8_t *grid;
    int err = grid_read(argv[1], &w, &h, &grid);
    if (err) {
        fprintf(stderr, "%s: %s\n", argv[1], grid_strerror(err));
        return 1;
    }
    const double read_ms = timing_now_ms() - t0;
    const size_t n = grid_cells(w, h);

    /* --- simulação no dispositivo ---
     * Com gens == 0 a saída é a própria entrada: nada vai para a GPU (sem
     * alocar os dois buffers, sem cópias nem aquecimento), e h2d/compute/d2h
     * ficam 0. A verificação de offload acima continua valendo, então o
     * binário recusa rodar sem GPU mesmo nesse caso. Assim uma grade que cabe
     * na RAM mas não cabe duas vezes na GPU ainda pode ser regravada. */
    struct device_run r = {0};
    if (gens > 0 && run_on_device(grid, w, h, gens, reduce_every, dev, host, &r))
        return 1;
    const double h2d_ms = r.h2d_ms, compute_ms = r.compute_ms, d2h_ms = r.d2h_ms;
    const uint64_t pop = r.pop;
    const int pop_known = r.pop_known;
    const long gens_run = r.gens_run, readbacks = r.readbacks;

    /* autoverificação: a população do dispositivo bate com a do host */
    const uint64_t host_pop = grid_population(grid, n);
    if (pop_known && host_pop != pop) {
        fprintf(stderr, "ERRO: populacao do dispositivo (%" PRIu64 ") difere da do host (%" PRIu64 ")\n",
                pop, host_pop);
        return 1;
    }

    /* --- escrita --- */
    t0 = timing_now_ms();
    err = grid_write(argv[2], w, h, grid);
    if (err) {
        fprintf(stderr, "%s: %s\n", argv[2], grid_strerror(err));
        return 1;
    }
    const double write_ms = timing_now_ms() - t0;

    printf("checksum %016" PRIx64 "\n", grid_checksum(grid, n));
    fflush(stdout);

    char extra[256];
    snprintf(extra, sizeof extra,
             "device=%d devices=%d offload=gpu reduce_every=%ld readbacks=%ld pop=%" PRIu64,
             dev, ndev, reduce_every, readbacks, host_pop);
    struct timing_report rep = {
        .version = "omp_gpu", .w = w, .h = h, .gens = gens, .gens_run = gens_run,
        .procs = 1, .threads = 1,
        .read_ms = read_ms, .h2d_ms = h2d_ms, .compute_ms = compute_ms,
        .d2h_ms = d2h_ms, .write_ms = write_ms,
        .total_ms = timing_now_ms() - t_start,
    };
    timing_print(stderr, &rep, extra);
    free(grid);
    return 0;
}
