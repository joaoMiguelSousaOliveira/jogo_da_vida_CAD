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
 * Medições (stderr, uma linha parseável):
 *   TIMING variant=.. w=.. h=.. gens=.. gens_run=.. readbacks=.. read_ms=..
 *          h2d_ms=.. kernel_ms=.. d2h_ms=.. write_ms=.. pop=..
 *   kernel_ms mede o laço de gerações no device (cudaEvent), separado das cópias
 *   host<->device da grade e do I/O de arquivo, como pede a proposta.
 *   ATENÇÃO: o laço inclui a contagem de população (fundida ao kernel de passo)
 *   e as leituras síncronas dela (`readbacks`): 1 na última geração, mais uma a
 *   cada K gerações com LIFE_REDUCE_EVERY=K. Para tempo por geração use
 *   kernel_ms / gens_run (não gens: com extinção antecipada gens_run < gens).
 *   Para isolar o custo da redução, compare execuções com K=0 e K=1.
 *
 * Os dois buffers ficam no device durante toda a simulação.
 */
#define _FILE_OFFSET_BITS 64
#include "grid_io.h"

#include <cuda_runtime.h>

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define BX 32   /* threads por bloco em x (colunas) — 1 warp por linha */
#define BY 8    /* threads por bloco em y (linhas)  — 256 threads/bloco */
#define TILE_W (BX + 2)
#define TILE_H (BY + 2)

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

/* Módulo não negativo (valores de -1 até h+BY). */
__device__ __forceinline__ int wrap(int x, int n)
{
    x %= n;
    return x < 0 ? x + n : x;
}

/*
 * Redução da população do bloco: soma por warp com __shfl_down_sync, soma dos
 * 8 warps na memória compartilhada, e UM atomicAdd por bloco no contador global.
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

/* ---------- Kernel com tiling: tile + halo na memória compartilhada ------- */
template <bool COUNT>
__global__ void step_tiled(const uint8_t *__restrict__ src,
                           uint8_t *__restrict__ dst,
                           int w, int h, unsigned long long *pop)
{
    __shared__ uint8_t tile[TILE_H][TILE_W];

    int j0 = blockIdx.x * BX;
    int i0 = blockIdx.y * BY;
    int tid = threadIdx.y * BX + threadIdx.x;

    /* Carga cooperativa do tile (BY+2) x (BX+2), com fronteira toroidal.
     * Threads fora da grade também carregam e participam da barreira. */
    for (int idx = tid; idx < TILE_H * TILE_W; idx += BX * BY) {
        int ti = idx / TILE_W;
        int tj = idx % TILE_W;
        int gi = wrap(i0 + ti - 1, h);
        int gj = wrap(j0 + tj - 1, w);
        tile[ti][tj] = src[(size_t)gi * w + gj];
    }
    __syncthreads();

    int j = j0 + threadIdx.x;
    int i = i0 + threadIdx.y;
    int next = 0;

    if (i < h && j < w) {
        int ty = threadIdx.y + 1;
        int tx = threadIdx.x + 1;
        int n = tile[ty - 1][tx - 1] + tile[ty - 1][tx] + tile[ty - 1][tx + 1]
              + tile[ty][tx - 1]                        + tile[ty][tx + 1]
              + tile[ty + 1][tx - 1] + tile[ty + 1][tx] + tile[ty + 1][tx + 1];

        next = rule(tile[ty][tx], n);
        dst[(size_t)i * w + j] = (uint8_t)next;
    }

    if (COUNT) block_reduce_add(next, pop);
}

/* ------------------------------ host ------------------------------------- */

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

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

int main(int argc, char **argv)
{
    if (argc < 4 || argc > 5) {
        fprintf(stderr, "uso: %s entrada.bin saida.bin geracoes [basic|tiled]\n", argv[0]);
        return 2;
    }

    char *endp = NULL;
    long gens = strtol(argv[3], &endp, 10);
    if (*endp != '\0' || gens < 0) {
        fprintf(stderr, "geracoes deve ser um inteiro >= 0\n");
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
    if (re && *re) reduce_every = strtol(re, NULL, 10);
    if (reduce_every < 0) reduce_every = 0;

    /* --- leitura (I/O oficial do projeto) --- */
    double t_read0 = now_ms();
    int32_t w, h;
    uint8_t *host;
    int err = grid_read(argv[1], &w, &h, &host);
    if (err) {
        fprintf(stderr, "%s: %s\n", argv[1], grid_strerror(err));
        return 1;
    }
    double read_ms = now_ms() - t_read0;

    size_t n = grid_cells(w, h);
    dim3 block(BX, BY);
    /* Limite da versão CUDA: o eixo y da grade aceita no máximo 65535 blocos,
     * e cada bloco cobre BY=8 linhas, logo altura <= 524.280. Isso é MENOR que o
     * GRID_MAX_DIM (2^20) do grid_io; está fora do escopo do projeto (N <= 32768).
     * Ver a seção "Limites" do README. */
    dim3 grid((w + BX - 1) / BX, (h + BY - 1) / BY);
    if (grid.y > 65535) {
        fprintf(stderr,
                "altura %d excede o limite da versao CUDA (%d linhas); "
                "veja a secao Limites do README\n",
                h, 65535 * BY);
        free(host);
        return 1;
    }

    uint8_t *d_cur, *d_nxt;
    unsigned long long *d_pop;
    CUDA_CHECK(cudaMalloc(&d_cur, n));
    CUDA_CHECK(cudaMalloc(&d_nxt, n));
    CUDA_CHECK(cudaMalloc(&d_pop, sizeof(unsigned long long)));

    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2));
    CUDA_CHECK(cudaEventCreate(&e3));

    /* --- host -> device --- */
    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpy(d_cur, host, n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e1));

    /* aquecimento: 1 passo que escreve em d_nxt e não altera o estado (sem swap) */
    launch(tiled, 0, grid, block, d_cur, d_nxt, w, h, d_pop);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    /* --- simulação: tudo no device, troca de ponteiros a cada geração --- */
    unsigned long long pop = 0;
    int pop_known = 0;
    long gens_run = 0;       /* geracoes realmente executadas (< gens se houver extincao) */
    long readbacks = 0;      /* leituras sincronas da populacao no laco */
    cudaEvent_t k0, k1;
    CUDA_CHECK(cudaEventCreate(&k0));
    CUDA_CHECK(cudaEventCreate(&k1));
    CUDA_CHECK(cudaEventRecord(k0));

    for (long g = 0; g < gens; g++) {
        int last = (g == gens - 1);
        int check = (reduce_every > 0 && ((g + 1) % reduce_every == 0));
        if (last || check) {
            CUDA_CHECK(cudaMemsetAsync(d_pop, 0, sizeof(unsigned long long)));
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
    float kernel_ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, k0, k1));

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
    double t_w0 = now_ms();
    err = grid_write(argv[2], w, h, host);
    if (err) {
        fprintf(stderr, "%s: %s\n", argv[2], grid_strerror(err));
        return 1;
    }
    double write_ms = now_ms() - t_w0;

    printf("checksum %016" PRIx64 "\n", grid_checksum(host, n));

    fprintf(stderr,
            "TIMING variant=%s w=%d h=%d gens=%ld gens_run=%ld readbacks=%ld "
            "read_ms=%.3f h2d_ms=%.3f kernel_ms=%.3f d2h_ms=%.3f write_ms=%.3f "
            "pop=%" PRIu64 "\n",
            variant, w, h, gens, gens_run, readbacks, read_ms, h2d_ms, kernel_ms,
            d2h_ms, write_ms, host_pop);

    cudaFree(d_cur);
    cudaFree(d_nxt);
    cudaFree(d_pop);
    free(host);
    return 0;
}
