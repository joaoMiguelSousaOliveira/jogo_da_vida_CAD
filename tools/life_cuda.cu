/*
 * life_cuda — Versão CUDA do Jogo da Vida (B3/S23, Moore, toroidal).
 *
 * Uso: life_cuda entrada.bin saida.bin geracoes [basic|tiled]
 *
 * Interface exigida pelos testes:
 *   <simulador> <entrada.bin> <saida.bin> <geracoes>
 * Roda exatamente <geracoes> gerações e grava a grade final em <saida.bin>.
 * Imprime no stdout SOMENTE a linha "checksum <FNV-1a 64 bits>" (igual à life_seq).
 *
 * Variantes do kernel (4º argumento, ou variável de ambiente LIFE_VARIANT):
 *   basic  uma thread por célula, lê direto da memória global (padrão)
 *   tiled  tile 34x10 na memória compartilhada (32x8 + halo de 1 célula)
 *
 * Variáveis de ambiente:
 *   LIFE_VARIANT       basic | tiled
 *   LIFE_REDUCE_EVERY  K > 0: conta a população a cada K gerações e para se
 *                      ela zerar (a grade vazia permanece vazia, então a saída
 *                      é idêntica). 0 (padrão): conta só na última geração.
 *
 * Medição: contrato de include/timing.h (uma linha TIMING no stderr).
 *   version     cuda_basic | cuda_tiled;  procs=1 threads=1
 *   h2d_ms      cópia da grade host -> device (cudaEvent)
 *   compute_ms  laço de gerações no device (cudaEvent, GPU sincronizada antes
 *               de ler o tempo). Inclui a contagem de população (fundida ao
 *               kernel de passo) e as leituras síncronas dela (`readbacks`):
 *               1 na última geração, mais uma a cada K gerações com
 *               LIFE_REDUCE_EVERY=K. Para isolar o custo da redução, compare
 *               execuções com K=0 e K=1. Tempo por geração: compute_ms/gens_run
 *               (com extinção antecipada, gens_run < gens).
 *   d2h_ms      cópia da grade device -> host (cudaEvent)
 *   extras      variant, gpu (nome, espaços trocados por _), cc (compute
 *               capability), reduce_every, readbacks, pop (população final)
 *
 * Antes do cronômetro, as DUAS instanciações do kernel escolhido (com e sem
 * contagem) rodam uma vez: com o carregamento preguiçoso de módulos do CUDA 12
 * (e JIT de PTX em GPUs sem SASS no binário), a 1ª chamada de cada kernel
 * custa caro e não pode cair dentro de compute_ms.
 *
 * Os dois buffers ficam no device durante toda a simulação.
 */
#define _FILE_OFFSET_BITS 64
/* clock_gettime (timing.h): o g++ já define _POSIX_C_SOURCE em modo C++, e o
 * nvcc inclui cuda_runtime.h antes deste arquivo; só define se faltar. */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "grid_io.h"
#include "timing.h"

#include <cuda_runtime.h>

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BX 32   /* threads por bloco em x (colunas) — 1 warp por linha */
#define BY 8    /* threads por bloco em y (linhas)  — 256 threads/bloco */
#define TILE_W (BX + 2)
#define TILE_H (BY + 2)

/* block_reduce_add supõe 1 warp completo por linha do bloco: a redução por
 * __shfl_down_sync cobre 32 lanes e warp_sum tem uma entrada por linha. */
static_assert(BX == 32, "block_reduce_add exige BX == 32 (um warp por linha do bloco)");

/* Limite da versão CUDA: o eixo y da grade de blocos aceita no máximo 65535
 * blocos e cada bloco cobre BY linhas. Ver a seção "Limites" do README. */
#define CUDA_MAX_GRID_Y 65535
#define CUDA_MAX_HEIGHT ((int32_t)CUDA_MAX_GRID_Y * BY)

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t e_ = (call);                                               \
        if (e_ != cudaSuccess) {                                               \
            fprintf(stderr, "erro CUDA em %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(e_));                                   \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

/* Regra B3/S23 dado o estado atual e o número de vizinhos vivos. */
__device__ __forceinline__ uint8_t rule(uint8_t alive, int n)
{
    return (uint8_t)((n == 3) || (alive && n == 2));
}

/* Índice toroidal para x em [-1, n + BX]. O caso comum (0 <= x < n) não faz
 * divisão; o módulo só roda nas bordas da grade e em grades mais estreitas
 * que o bloco (n < BX, onde x - n ainda pode passar de n). */
__device__ __forceinline__ int wrap(int x, int n)
{
    if (x < 0) return x + n;
    if (x >= n) return x % n;
    return x;
}

/*
 * Redução da população do bloco: soma por warp com __shfl_down_sync, soma dos
 * BY warps na memória compartilhada, e UM atomicAdd por bloco no contador global.
 * Todas as threads do bloco DEVEM chamar esta função (sem return antecipado).
 */
__device__ __forceinline__ void block_reduce_add(int v, unsigned long long *pop)
{
    __shared__ int warp_sum[BY];                 /* 1 warp por linha do bloco */
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);

    int tid = threadIdx.y * BX + threadIdx.x;
    if ((tid & 31) == 0)
        warp_sum[tid >> 5] = v;
    __syncthreads();

    if (tid == 0) {
        int s = 0;
        for (int k = 0; k < BY; k++)
            s += warp_sum[k];
        if (s) atomicAdd(pop, (unsigned long long)s);
    }
}

/* ---------- Kernel básico: uma thread por célula, leitura direta ---------- */
template <bool COUNT>
__global__ void step_basic(const uint8_t *__restrict__ src,
                           uint8_t *__restrict__ dst,
                           int w, int h, unsigned long long *pop)
{
    int j = blockIdx.x * BX + threadIdx.x;
    int i = blockIdx.y * BY + threadIdx.y;
    int next = 0;

    if (i < h && j < w) {
        int im1 = (i == 0) ? h - 1 : i - 1;
        int ip1 = (i + 1 == h) ? 0 : i + 1;
        int jm1 = (j == 0) ? w - 1 : j - 1;
        int jp1 = (j + 1 == w) ? 0 : j + 1;

        const uint8_t *r0 = src + (size_t)im1 * w;
        const uint8_t *r1 = src + (size_t)i * w;
        const uint8_t *r2 = src + (size_t)ip1 * w;

        int n = r0[jm1] + r0[j] + r0[jp1]
              + r1[jm1]         + r1[jp1]
              + r2[jm1] + r2[j] + r2[jp1];

        next = rule(r1[j], n);
        dst[(size_t)i * w + j] = (uint8_t)next;
    }

    if (COUNT) block_reduce_add(next, pop);
}

/* ---------- Kernel com tiling: tile + halo na memória compartilhada -------
 *
 * Carga do tile (BY+2) x (BX+2) = 340 células com wrap toroidal: as 256 threads
 * percorrem o tile em ordem linear (2 passadas). wrap() só divide nas bordas da
 * grade; a versão anterior fazia um módulo pela largura e pela altura por
 * elemento e era ~5-10% mais lenta.
 *
 * Duas alternativas foram medidas e descartadas (RTX 2060 SUPER, 500 ger.):
 * cada thread carregar a própria célula e as threads de borda carregarem o
 * halo (+18-25%), e um laço 2D por linhas/colunas do tile (+30%). Nas duas
 * só as lanes 0-1 (ou 0 e 31) e os warps 0 e BY-1 fazem trabalho extra, e
 * o desvio custa mais que a divisão.
 *
 * Mesmo assim a tiled perde da basic (~1,65x). Hipótese, AINDA NÃO confirmada
 * com profiler (no WSL os contadores da GPU não estão acessíveis; medir com
 * Nsight Compute no NPAD): o cache L1 já captura o reuso dos 8 vizinhos que o
 * tile tenta explorar, e a tiled ainda paga a barreira,
 * 33% de células extras (halo) e a 2ª passada com só 84 de 256 threads
 * ativas. Ver a seção "Versão CUDA" do README.
 *
 * Threads fora da grade (última faixa de blocos) também carregam, com wrap,
 * porque as células de borda da grade precisam desses vizinhos, e todas
 * participam da barreira.
 */
template <bool COUNT>
__global__ void step_tiled(const uint8_t *__restrict__ src,
                           uint8_t *__restrict__ dst,
                           int w, int h, unsigned long long *pop)
{
    __shared__ uint8_t tile[TILE_H][TILE_W];

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int j = blockIdx.x * BX + tx;
    const int i = blockIdx.y * BY + ty;

    /* Carga cooperativa: as 256 threads percorrem as 340 células do tile em
     * ordem linear (2 passadas, quase todas as lanes ativas). */
    const int i0 = blockIdx.y * BY - 1, j0 = blockIdx.x * BX - 1;
    for (int idx = ty * BX + tx; idx < TILE_H * TILE_W; idx += BX * BY) {
        const int ti = idx / TILE_W, tj = idx % TILE_W;   /* constantes: mul/shift */
        tile[ti][tj] = src[(size_t)wrap(i0 + ti, h) * w + wrap(j0 + tj, w)];
    }
    __syncthreads();

    int next = 0;
    if (i < h && j < w) {
        const int y = ty + 1, x = tx + 1;
        int n = tile[y - 1][x - 1] + tile[y - 1][x] + tile[y - 1][x + 1]
              + tile[y][x - 1]                      + tile[y][x + 1]
              + tile[y + 1][x - 1] + tile[y + 1][x] + tile[y + 1][x + 1];

        next = rule(tile[y][x], n);
        dst[(size_t)i * w + j] = (uint8_t)next;
    }

    if (COUNT) block_reduce_add(next, pop);
}

/* ------------------------------ host ------------------------------------- */

/* Lança o kernel certo (variante x com/sem contagem de população). */
static void launch(int tiled, int count, dim3 grid, dim3 block,
                   const uint8_t *src, uint8_t *dst, int w, int h,
                   unsigned long long *pop)
{
    if (tiled) {
        if (count) step_tiled<true><<<grid, block>>>(src, dst, w, h, pop);
        else       step_tiled<false><<<grid, block>>>(src, dst, w, h, pop);
    } else {
        if (count) step_basic<true><<<grid, block>>>(src, dst, w, h, pop);
        else       step_basic<false><<<grid, block>>>(src, dst, w, h, pop);
    }
}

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

/* Copia o nome da GPU trocando o que não for [A-Za-z0-9._-] por '_', para
 * caber num campo key=value da linha TIMING (que é separada por espaços). */
static void sanitize(char *dst, size_t cap, const char *src)
{
    size_t k = 0;
    for (; src[k] && k + 1 < cap; k++) {
        char c = src[k];
        int ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                 (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '_';
        dst[k] = ok ? c : '_';
    }
    dst[k] = '\0';
}

static void height_error(int32_t h)
{
    fprintf(stderr,
            "altura %" PRId32 " excede o limite da versao CUDA (%" PRId32 " linhas); "
            "veja a secao Limites do README\n",
            h, CUDA_MAX_HEIGHT);
}

int main(int argc, char **argv)
{
    const double t_start = timing_now_ms();

    if (argc < 4 || argc > 5) {
        fprintf(stderr, "uso: %s entrada.bin saida.bin geracoes [basic|tiled]\n", argv[0]);
        return 2;
    }

    long gens;
    if (parse_nonneg(argv[3], &gens)) {
        fprintf(stderr, "geracoes deve ser um inteiro >= 0: '%s'\n", argv[3]);
        return 2;
    }

    const char *variant = (argc == 5) ? argv[4] : getenv("LIFE_VARIANT");
    if (!variant || !*variant) variant = "basic";
    int tiled;
    if (strcmp(variant, "basic") == 0)      tiled = 0;
    else if (strcmp(variant, "tiled") == 0) tiled = 1;
    else {
        fprintf(stderr, "variante desconhecida: %s (use basic ou tiled)\n", variant);
        return 2;
    }

    long reduce_every = 0;
    const char *re = getenv("LIFE_REDUCE_EVERY");
    /* Definida (mesmo vazia) => precisa ser válida: um LIFE_REDUCE_EVERY= em
     * branco num script de job não pode virar K=0 em silêncio. */
    if (re && parse_nonneg(re, &reduce_every)) {
        fprintf(stderr, "LIFE_REDUCE_EVERY deve ser um inteiro >= 0: '%s'\n", re);
        return 2;
    }

    /* --- leitura (I/O oficial do projeto) ---
     * O cabeçalho é lido antes do arquivo inteiro para rejeitar uma altura
     * acima do limite da versão CUDA sem pagar a leitura de toda a grade. */
    double t0 = timing_now_ms();
    int32_t w, h;
    int err = grid_read_header(argv[1], &w, &h);
    if (err) {
        fprintf(stderr, "%s: %s\n", argv[1], grid_strerror(err));
        return 1;
    }
    if (h > CUDA_MAX_HEIGHT) {
        height_error(h);
        return 1;
    }
    uint8_t *host;
    err = grid_read(argv[1], &w, &h, &host);
    if (err) {
        fprintf(stderr, "%s: %s\n", argv[1], grid_strerror(err));
        return 1;
    }
    /* grid_read reabre o arquivo e relê as dimensões: se ele foi trocado entre
     * as duas leituras, a nova altura também precisa respeitar o limite. */
    if (h > CUDA_MAX_HEIGHT) {
        height_error(h);
        free(host);
        return 1;
    }
    const double read_ms = timing_now_ms() - t0;

    /* GPU usada (vai para o TIMING). */
    int dev = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    char gpu_name[sizeof prop.name];
    sanitize(gpu_name, sizeof gpu_name, prop.name);

    size_t n = grid_cells(w, h);
    dim3 block(BX, BY);
    dim3 grid((w + BX - 1) / BX, (h + BY - 1) / BY);

    uint8_t *d_cur, *d_nxt;
    unsigned long long *d_pop;
    CUDA_CHECK(cudaMalloc(&d_cur, n));
    CUDA_CHECK(cudaMalloc(&d_nxt, n));
    CUDA_CHECK(cudaMalloc(&d_pop, sizeof(unsigned long long)));

    cudaEvent_t e0, e1, e2, e3, k0, k1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2));
    CUDA_CHECK(cudaEventCreate(&e3));
    CUDA_CHECK(cudaEventCreate(&k0));
    CUDA_CHECK(cudaEventCreate(&k1));

    /* --- host -> device --- */
    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpy(d_cur, host, n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e1));

    /* --- aquecimento (fora do cronômetro) ---
     * As duas instanciações do kernel escolhido, mais o memset e a leitura do
     * contador que o laço usa. Escrevem só em d_nxt e d_pop: o estado (d_cur)
     * não muda, e d_pop é zerado de novo antes de cada contagem do laço. */
    unsigned long long pop = 0;
    CUDA_CHECK(cudaMemsetAsync(d_pop, 0, sizeof pop));
    launch(tiled, 0, grid, block, d_cur, d_nxt, w, h, d_pop);
    CUDA_CHECK(cudaGetLastError());
    launch(tiled, 1, grid, block, d_cur, d_nxt, w, h, d_pop);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&pop, d_pop, sizeof pop, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    /* --- simulação: tudo no device, troca de ponteiros a cada geração --- */
    int pop_known = 0;
    long gens_run = 0;       /* gerações realmente executadas (< gens se houver extinção) */
    long readbacks = 0;      /* leituras síncronas da população no laço */
    CUDA_CHECK(cudaEventRecord(k0));

    for (long g = 0; g < gens; g++) {
        int last = (g == gens - 1);
        int check = (reduce_every > 0 && ((g + 1) % reduce_every == 0));
        if (last || check) {
            CUDA_CHECK(cudaMemsetAsync(d_pop, 0, sizeof pop));
            launch(tiled, 1, grid, block, d_cur, d_nxt, w, h, d_pop);
        } else {
            launch(tiled, 0, grid, block, d_cur, d_nxt, w, h, d_pop);
        }
        CUDA_CHECK(cudaGetLastError());
        uint8_t *tmp = d_cur; d_cur = d_nxt; d_nxt = tmp;
        gens_run++;

        if (last || check) {
            CUDA_CHECK(cudaMemcpy(&pop, d_pop, sizeof pop, cudaMemcpyDeviceToHost));
            readbacks++;
            pop_known = 1;
            if (pop == 0) break;   /* extinção: grade vazia continua vazia */
        }
    }

    CUDA_CHECK(cudaEventRecord(k1));
    CUDA_CHECK(cudaEventSynchronize(k1));
    float compute_ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&compute_ms, k0, k1));

    /* --- device -> host --- */
    CUDA_CHECK(cudaEventRecord(e2));
    CUDA_CHECK(cudaMemcpy(host, d_cur, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e3));
    CUDA_CHECK(cudaEventSynchronize(e3));
    float h2d_ms = 0.f, d2h_ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, e0, e1));
    CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, e2, e3));

    /* autoverificação barata: a população do device precisa bater com a do host */
    uint64_t host_pop = grid_population(host, n);
    if (pop_known && host_pop != (uint64_t)pop) {
        fprintf(stderr, "ERRO: populacao do device (%llu) difere da do host (%" PRIu64 ")\n",
                pop, host_pop);
        return 1;
    }

    /* --- escrita (I/O oficial) --- */
    t0 = timing_now_ms();
    err = grid_write(argv[2], w, h, host);
    if (err) {
        fprintf(stderr, "%s: %s\n", argv[2], grid_strerror(err));
        return 1;
    }
    const double write_ms = timing_now_ms() - t0;

    printf("checksum %016" PRIx64 "\n", grid_checksum(host, n));

    char extra[512];
    snprintf(extra, sizeof extra,
             "variant=%s gpu=%s cc=%d.%d reduce_every=%ld readbacks=%ld pop=%" PRIu64,
             variant, gpu_name, prop.major, prop.minor, reduce_every, readbacks, host_pop);

    struct timing_report rep;
    rep.version = tiled ? "cuda_tiled" : "cuda_basic";
    rep.w = w;
    rep.h = h;
    rep.gens = gens;
    rep.gens_run = gens_run;
    rep.procs = 1;
    rep.threads = 1;
    rep.read_ms = read_ms;
    rep.h2d_ms = h2d_ms;
    rep.compute_ms = compute_ms;
    rep.d2h_ms = d2h_ms;
    rep.write_ms = write_ms;
    rep.total_ms = timing_now_ms() - t_start;
    timing_print(stderr, &rep, extra);

    cudaFree(d_cur);
    cudaFree(d_nxt);
    cudaFree(d_pop);
    free(host);
    return 0;
}
