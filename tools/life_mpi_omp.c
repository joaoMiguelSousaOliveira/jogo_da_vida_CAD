/*
 * life_mpi_omp — Jogo da Vida (B3/S23, Moore, toroidal) com MPI + OpenMP.
 *
 * Uso: mpirun -np P life_mpi_omp entrada.bin saida.bin geracoes
 *      (OMP_NUM_THREADS=T threads por processo)
 *
 * Interface igual à das outras versões: roda exatamente <geracoes> gerações,
 * grava a grade final em <saida.bin> e imprime no stdout SOMENTE a linha
 * "checksum <FNV-1a 64 bits>" (rank 0). Tempos no stderr (contrato TIMING).
 *
 * Decomposição: 1D por faixas de linhas (grid_partition: o resto da divisão
 * vai para os primeiros ranks). Exige altura >= P. Cada rank guarda as suas
 * linhas mais 2 linhas fantasma (halo), trocadas a cada geração com os
 * vizinhos de cima e de baixo num ANEL (a fronteira toroidal liga o último
 * rank ao primeiro; com P = 1 o rank troca consigo mesmo).
 *
 * Cálculo: o mesmo núcleo da sequencial (life_row, include/life_kernel.h),
 * com `#pragma omp parallel for schedule(static)` sobre as linhas locais.
 * MPI_Init_thread em modo FUNNELED: só a thread mestre chama MPI, fora das
 * regiões paralelas. Os buffers são inicializados em paralelo com o mesmo
 * escalonamento (first touch), para o NUMA pôr cada página perto da thread
 * que vai usá-la.
 *
 * Variáveis de ambiente:
 *   LIFE_HALO          overlap (padrão): MPI_Isend/Irecv do halo, calcula as
 *                      linhas do miolo (que não dependem do halo) enquanto
 *                      ele chega, espera, e calcula a 1ª e a última linha.
 *                      sendrecv: troca bloqueante (MPI_Sendrecv) e depois
 *                      calcula tudo. Comparar os dois mede o ganho da
 *                      sobreposição de comunicação com cálculo.
 *   LIFE_REDUCE_EVERY  K > 0: população global (MPI_Allreduce) a cada K
 *                      gerações, parando se ela zerar (a grade vazia continua
 *                      vazia, então a saída é idêntica). 0 (padrão): só na
 *                      última geração.
 *
 * I/O: o rank 0 lê o arquivo inteiro e distribui as faixas (MPI_Scatterv);
 * no fim reúne (MPI_Gatherv) e grava. read_ms/write_ms incluem essa
 * distribuição/reunião. Contagens em LINHAS (tipo derivado de w bytes), para
 * não estourar o int do MPI em grades grandes.
 *
 * Medição (include/timing.h), impressa pelo rank 0:
 *   compute_ms  laço de gerações (cálculo + troca de halo + redução), MÁXIMO
 *               entre os ranks, depois de um MPI_Barrier
 *   comm_ms     (extra) tempo de comunicação dentro do laço, MÁXIMO entre os
 *               ranks: troca de halo + Allreduce. No modo overlap só conta o
 *               que NÃO foi escondido atrás do cálculo (postar + esperar).
 *   threads     tamanho REAL da equipe OpenMP (omp_get_num_threads), o menor
 *               entre os ranks; se variar, o maior vai no extra threads_max
 *   total_ms    relógio do host, de antes do MPI_Init_thread até depois do
 *               MPI_Finalize (a linha TIMING é impressa depois do Finalize)
 *   extras      halo, reduce_every, reductions, pop
 *
 * Argumentos e variáveis de ambiente valem os do RANK 0, transmitidos aos
 * outros por MPI_Bcast: os ranks nunca divergem sobre gerações, K ou halo.
 */
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#include "grid_io.h"
#include "life_kernel.h"
#include "timing.h"

#include <mpi.h>
#include <omp.h>

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Tags da troca de halo. Com P == 2 os vizinhos de cima e de baixo são o
 * mesmo rank, então a direção precisa estar na tag. */
#define TAG_TO_UP   0   /* minha 1ª linha -> vizinho de cima (vira o halo de baixo dele) */
#define TAG_TO_DOWN 1   /* minha última linha -> vizinho de baixo (vira o halo de cima dele) */

static double now_ms(void) { return MPI_Wtime() * 1e3; }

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

/* Calcula as linhas locais [i0, i1] (índices do buffer com halo: a linha 1 é
 * a primeira do rank) de `cur` para `nxt`. */
static void step_rows(const uint8_t *cur, uint8_t *nxt, int32_t w,
                      int32_t i0, int32_t i1)
{
    const size_t W = (size_t)w;
#pragma omp parallel for schedule(static)
    for (int32_t i = i0; i <= i1; i++)
        life_row(cur + (size_t)(i - 1) * W, cur + (size_t)i * W,
                 cur + (size_t)(i + 1) * W, nxt + (size_t)i * W, w);
}

/* Primeira e última linha locais (as que leem o halo) numa só região
 * paralela (antes eram duas, uma por linha). A região usa a equipe inteira
 * de propósito: limitar com num_threads(2) mudava o tamanho da equipe a cada
 * geração e, com OMP_PROC_BIND, deixava o laço até 20% mais lento (medido em
 * 4096², 1x6 e 2x3). */
static void step_edges(const uint8_t *cur, uint8_t *nxt, int32_t w, int32_t rows)
{
    const size_t W = (size_t)w;
    const int32_t edge[2] = {1, rows};
    const int n = (rows > 1) ? 2 : 1;
#pragma omp parallel for schedule(static)
    for (int k = 0; k < n; k++) {
        const int32_t i = edge[k];
        life_row(cur + (size_t)(i - 1) * W, cur + (size_t)i * W,
                 cur + (size_t)(i + 1) * W, nxt + (size_t)i * W, w);
    }
}

/* Células vivas nas linhas locais 1..rows. */
static uint64_t local_population(const uint8_t *buf, int32_t w, int32_t rows)
{
    const size_t W = (size_t)w;
    uint64_t pop = 0;
#pragma omp parallel for schedule(static) reduction(+ : pop)
    for (int32_t i = 1; i <= rows; i++) {
        const uint8_t *r = buf + (size_t)i * W;
        uint64_t s = 0;
        for (size_t j = 0; j < W; j++)
            s += r[j];
        pop += s;
    }
    return pop;
}

/* Rank 0 imprime a mensagem; todos finalizam e saem com `code`. */
#define FAIL_ALL(code, ...)                                                    \
    do {                                                                       \
        if (rank == 0) fprintf(stderr, __VA_ARGS__);                           \
        MPI_Finalize();                                                        \
        return (code);                                                         \
    } while (0)

/* Rank 0 valida argumentos e ambiente; todos recebem o resultado por Bcast.
 * Assim os ranks nunca divergem sobre gerações, K ou modo de halo (o que os
 * faria entrar em coletivas diferentes e travar), mesmo que o lançador passe
 * ambientes diferentes a cada rank. Retorna 0 ou o código de saída. */
enum { CFG_STATUS, CFG_GENS, CFG_REDUCE, CFG_OVERLAP, CFG_N };
static int parse_config(int rank, int argc, char **argv, long cfg[CFG_N])
{
    if (rank == 0) {
        long gens = 0, reduce_every = 0, overlap = 1, status = 0;
        const char *re = getenv("LIFE_REDUCE_EVERY");
        const char *halo = getenv("LIFE_HALO");
        if (!halo || !*halo) halo = "overlap";
        if (argc != 4) {
            fprintf(stderr, "uso: mpirun -np P %s entrada.bin saida.bin geracoes\n", argv[0]);
            status = 2;
        } else if (parse_nonneg(argv[3], &gens)) {
            fprintf(stderr, "geracoes deve ser um inteiro >= 0: '%s'\n", argv[3]);
            status = 2;
        } else if (re && parse_nonneg(re, &reduce_every)) {
            /* definida, mesmo vazia => precisa ser válida */
            fprintf(stderr, "LIFE_REDUCE_EVERY deve ser um inteiro >= 0: '%s'\n", re);
            status = 2;
        } else if (strcmp(halo, "overlap") == 0) {
            overlap = 1;
        } else if (strcmp(halo, "sendrecv") == 0) {
            overlap = 0;
        } else {
            fprintf(stderr, "LIFE_HALO desconhecido: %s (use overlap ou sendrecv)\n", halo);
            status = 2;
        }
        cfg[CFG_STATUS] = status;
        cfg[CFG_GENS] = gens;
        cfg[CFG_REDUCE] = reduce_every;
        cfg[CFG_OVERLAP] = overlap;
    }
    MPI_Bcast(cfg, CFG_N, MPI_LONG, 0, MPI_COMM_WORLD);
    return (int)cfg[CFG_STATUS];
}

int main(int argc, char **argv)
{
    /* total_ms usa o relógio do host para incluir MPI_Init_thread e
     * MPI_Finalize (o MPI_Wtime só vale entre os dois). */
    const double t_start = timing_now_ms();

    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    /* Suporte a threads decidido em conjunto: se faltar em qualquer rank,
     * todos saem juntos. */
    int funneled = (provided >= MPI_THREAD_FUNNELED), all_funneled = 0;
    MPI_Allreduce(&funneled, &all_funneled, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!all_funneled)
        FAIL_ALL(1, "a biblioteca MPI nao oferece MPI_THREAD_FUNNELED em todos os ranks\n");

    long cfg[CFG_N] = {0};
    int st = parse_config(rank, argc, argv, cfg);
    if (st) {
        MPI_Finalize();
        return st;
    }
    const long gens = cfg[CFG_GENS];
    const long reduce_every = cfg[CFG_REDUCE];
    const int overlap = (int)cfg[CFG_OVERLAP];
    const char *halo = overlap ? "overlap" : "sendrecv";

    /* --- leitura no rank 0 e distribuição das faixas --- */
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = now_ms();

    int32_t hdr[3] = {0, 0, 0};          /* w, h, erro */
    uint8_t *full = NULL;
    if (rank == 0) {
        hdr[2] = grid_read(argv[1], &hdr[0], &hdr[1], &full);
        if (hdr[2]) full = NULL;
    }
    MPI_Bcast(hdr, 3, MPI_INT32_T, 0, MPI_COMM_WORLD);
    if (hdr[2])
        FAIL_ALL(1, "%s: %s\n", argv[1], grid_strerror(hdr[2]));
    const int32_t w = hdr[0], h = hdr[1];
    if (h < P) {
        free(full);
        FAIL_ALL(1, "altura %" PRId32 " menor que o numero de processos (%d): "
                    "cada rank precisa de pelo menos 1 linha; use -np <= %" PRId32 "\n",
                 h, P, h);
    }

    int32_t rows, row0;
    grid_partition(h, P, rank, &rows, &row0);

    /* Contagens e deslocamentos em linhas, para Scatterv/Gatherv. */
    int *counts = malloc((size_t)P * sizeof *counts);
    int *displs = malloc((size_t)P * sizeof *displs);
    if (!counts || !displs) MPI_Abort(MPI_COMM_WORLD, 1);
    for (int r = 0; r < P; r++) {
        int32_t rr, r0;
        grid_partition(h, P, r, &rr, &r0);
        counts[r] = rr;
        displs[r] = r0;
    }

    MPI_Datatype row_t;
    MPI_Type_contiguous(w, MPI_UINT8_T, &row_t);
    MPI_Type_commit(&row_t);

    /* Buffers locais: (rows + 2) linhas; a 0 e a rows+1 são o halo. */
    const size_t W = (size_t)w;
    const size_t local_bytes = (size_t)(rows + 2) * W;
    uint8_t *cur = malloc(local_bytes);
    uint8_t *nxt = malloc(local_bytes);
    if (!cur || !nxt) {
        fprintf(stderr, "rank %d: memoria insuficiente (%zu bytes)\n", rank, 2 * local_bytes);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    /* First touch com o mesmo escalonamento do cálculo (linhas 1..rows). A
     * mesma região mede quantas threads a equipe tem DE FATO (pode ser menor
     * que OMP_NUM_THREADS, ex.: com OMP_THREAD_LIMIT). */
    int team = 1;
#pragma omp parallel
    {
#pragma omp single
        team = omp_get_num_threads();
#pragma omp for schedule(static)
        for (int32_t i = 1; i <= rows; i++) {
            memset(cur + (size_t)i * W, 0, W);
            memset(nxt + (size_t)i * W, 0, W);
        }
    }
    /* O TIMING tem um só `threads`: o menor entre os ranks; se variar, o
     * maior vai no extra threads_max. */
    int team_min = 0, team_max = 0;
    MPI_Allreduce(&team, &team_min, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&team, &team_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    memset(cur, 0, W); memset(cur + (size_t)(rows + 1) * W, 0, W);
    memset(nxt, 0, W); memset(nxt + (size_t)(rows + 1) * W, 0, W);

    MPI_Scatterv(full, counts, displs, row_t, cur + W, rows, row_t, 0, MPI_COMM_WORLD);
    free(full);            /* o rank 0 não precisa da grade inteira durante o laço */
    full = NULL;
    MPI_Barrier(MPI_COMM_WORLD);
    const double read_ms = now_ms() - t0;

    const int up = (rank - 1 + P) % P;
    const int down = (rank + 1) % P;

    /* --- laço de gerações --- */
    uint64_t pop = 0;
    int pop_known = 0;
    long gens_run = 0, reductions = 0;
    double comm = 0.0;

    MPI_Barrier(MPI_COMM_WORLD);
    t0 = now_ms();

    for (long g = 0; g < gens; g++) {
        uint8_t *top = cur + W, *bottom = cur + (size_t)rows * W;
        uint8_t *ghost_top = cur, *ghost_bottom = cur + (size_t)(rows + 1) * W;

        if (overlap) {
            MPI_Request req[4];
            double tc = now_ms();
            MPI_Irecv(ghost_top, 1, row_t, up, TAG_TO_DOWN, MPI_COMM_WORLD, &req[0]);
            MPI_Irecv(ghost_bottom, 1, row_t, down, TAG_TO_UP, MPI_COMM_WORLD, &req[1]);
            MPI_Isend(top, 1, row_t, up, TAG_TO_UP, MPI_COMM_WORLD, &req[2]);
            MPI_Isend(bottom, 1, row_t, down, TAG_TO_DOWN, MPI_COMM_WORLD, &req[3]);
            comm += now_ms() - tc;

            /* Miolo: linhas 2..rows-1 não leem o halo. */
            if (rows > 2) step_rows(cur, nxt, w, 2, rows - 1);

            tc = now_ms();
            MPI_Waitall(4, req, MPI_STATUSES_IGNORE);
            comm += now_ms() - tc;

            /* Bordas da faixa, que dependem do halo. */
            step_edges(cur, nxt, w, rows);
        } else {
            double tc = now_ms();
            MPI_Sendrecv(top, 1, row_t, up, TAG_TO_UP,
                         ghost_bottom, 1, row_t, down, TAG_TO_UP,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Sendrecv(bottom, 1, row_t, down, TAG_TO_DOWN,
                         ghost_top, 1, row_t, up, TAG_TO_DOWN,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            comm += now_ms() - tc;
            step_rows(cur, nxt, w, 1, rows);
        }

        uint8_t *tmp = cur; cur = nxt; nxt = tmp;
        gens_run++;

        /* Passo BSP global: população somada entre todos os ranks. */
        const int last = (g == gens - 1);
        const int check = (reduce_every > 0 && ((g + 1) % reduce_every == 0));
        if (last || check) {
            uint64_t local = local_population(cur, w, rows);
            double tc = now_ms();
            MPI_Allreduce(&local, &pop, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
            comm += now_ms() - tc;
            reductions++;
            pop_known = 1;
            if (pop == 0) break;   /* todos os ranks veem o mesmo pop: saem juntos */
        }
    }

    const double my_compute = now_ms() - t0;
    double compute_ms = 0.0, comm_ms = 0.0;
    MPI_Reduce(&my_compute, &compute_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comm, &comm_ms, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* --- reunião no rank 0 e escrita --- */
    MPI_Barrier(MPI_COMM_WORLD);
    t0 = now_ms();
    if (rank == 0) {
        full = malloc(grid_cells(w, h));
        if (!full) {
            fprintf(stderr, "rank 0: memoria insuficiente para reunir a grade\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    MPI_Gatherv(cur + W, rows, row_t, full, counts, displs, row_t, 0, MPI_COMM_WORLD);

    int status = 0;
    char extra[256] = "";
    struct timing_report rep;
    memset(&rep, 0, sizeof rep);
    if (rank == 0) {
        const size_t n = grid_cells(w, h);
        const uint64_t host_pop = grid_population(full, n);
        if (pop_known && host_pop != pop) {
            fprintf(stderr, "ERRO: populacao do Allreduce (%" PRIu64 ") difere da grade "
                            "reunida (%" PRIu64 ")\n", pop, host_pop);
            status = 1;
        }
        int err = status ? 0 : grid_write(argv[2], w, h, full);
        if (err) {
            fprintf(stderr, "%s: %s\n", argv[2], grid_strerror(err));
            status = 1;
        }
        const double write_ms = now_ms() - t0;

        if (!status) {
            printf("checksum %016" PRIx64 "\n", grid_checksum(full, n));
            fflush(stdout);

            int len = snprintf(extra, sizeof extra,
                               "comm_ms=%.6f halo=%s reduce_every=%ld reductions=%ld pop=%" PRIu64,
                               comm_ms, halo, reduce_every, reductions, host_pop);
            if (team_max != team_min && len > 0 && (size_t)len < sizeof extra)
                snprintf(extra + len, sizeof extra - (size_t)len, " threads_max=%d", team_max);
            rep.version = "mpi_omp";
            rep.w = w;
            rep.h = h;
            rep.gens = gens;
            rep.gens_run = gens_run;
            rep.procs = P;
            rep.threads = team_min;
            rep.read_ms = read_ms;
            rep.compute_ms = compute_ms;
            rep.write_ms = write_ms;
        }
        free(full);
    }
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Type_free(&row_t);
    free(counts);
    free(displs);
    free(cur);
    free(nxt);
    MPI_Finalize();

    /* total_ms vai até depois do MPI_Finalize (relógio do host). */
    if (rank == 0 && !status) {
        rep.total_ms = timing_now_ms() - t_start;
        timing_print(stderr, &rep, extra);
    }
    return status;
}
