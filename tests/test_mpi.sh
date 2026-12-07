#!/usr/bin/env bash
# Testes da versão MPI + OpenMP (bin/life_mpi_omp).
#
# Uso:
#   tests/test_mpi.sh
#   MPIRUN="mpirun --oversubscribe --bind-to none" tests/test_mpi.sh   (padrão, Open MPI)
#   MPIRUN="mpiexec" tests/test_mpi.sh                                 (MPICH etc.)
#
# Roda:
#   [1] tests/run_tests.sh completo com -np 1 (T = 1 e 4). Com P > 1 ele não
#       serve inteiro: tem grades de altura 1-3, e a versão MPI exige h >= P.
#   [2] matriz P x T x halo contra o oráculo (bin/life_ref), bit a bit:
#       P = 1..4, T = 1, 2, 4, halo = overlap e sendrecv; tamanhos não
#       divisíveis por P, h == P, h == P + 1 e larguras 1, 2 e 3.
#   [3] contrato TIMING (tests/test_timing.sh) e procs/threads/comm_ms.
#   [4] LIFE_REDUCE_EVERY: extinção antecipada e número de reduções.
#   [5] erros de uso: h < P, LIFE_HALO inválido, argumentos inválidos (com o
#       código de saída exato; timeout conta como falha), ambiente diferente
#       por rank (vale o do rank 0) e OMP_THREAD_LIMIT (threads reais).
#
# Precisa do `timeout` do coreutils (com -k). Roda a partir da raiz do
# repositório e passa caminhos RELATIVOS aos scripts que recebem o simulador
# como uma string (run_tests.sh, test_timing.sh, validate.sh): eles a dividem
# em espaços, e um caminho absoluto com espaço quebraria.
#   [6] tests/validate.sh contra a life_seq em grades maiores.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 2
B="$ROOT/bin"
MPI_BIN="$B/life_mpi_omp"
MPI_REL="./bin/life_mpi_omp"     # para as strings SIM/validate (ver acima)
# --oversubscribe: P x T pode passar do número de núcleos da máquina de teste.
# --bind-to none: com várias threads por rank, o bind padrão do Open MPI
# (1 núcleo por rank) empilharia todas as threads no mesmo núcleo.
MPIRUN="${MPIRUN:-mpirun --oversubscribe --bind-to none}"
read -ra MPIRUN_CMD <<< "$MPIRUN"

if [ ! -x "$MPI_BIN" ]; then
    echo "bin/life_mpi_omp nao encontrado: rode 'make mpi'" >&2
    exit 2
fi

# Um LIFE_REDUCE_EVERY herdado do ambiente (vazio ou inválido num script de job)
# faria o simulador sair com erro de uso em testes que não têm nada a ver com
# ele. Os casos que precisam de um valor passam o seu explicitamente.
unset LIFE_REDUCE_EVERY

if ! timeout -k 1 5 true 2>/dev/null; then
    echo "esta suite precisa do 'timeout' do coreutils (com a opcao -k)" >&2
    exit 2
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

pass=0; fail=0
ok()  { pass=$((pass + 1)); printf '  ok    %s\n' "$1"; }
bad() { fail=$((fail + 1)); printf '  FALHA %s\n' "$1"; }

# Tempo máximo por execução: um erro na troca de halo costuma virar deadlock,
# e sem limite a suíte ficaria parada em vez de falhar.
MPI_TIMEOUT="${MPI_TIMEOUT:-60}"

# mpi <P> <T> <halo> <entrada> <saida> <geracoes>   (stdout/stderr em $TMP)
mpi() {
    local p="$1" t="$2" halo="$3"; shift 3
    OMP_NUM_THREADS="$t" LIFE_HALO="$halo" timeout -k 5 "$MPI_TIMEOUT" \
        "${MPIRUN_CMD[@]}" -np "$p" "$MPI_BIN" "$@" >"$TMP/stdout" 2>"$TMP/stderr"
    local st=$?
    [ "$st" = 124 ] && echo "timeout (${MPI_TIMEOUT}s): possivel deadlock" >> "$TMP/stderr"
    return "$st"
}

# ------------------------------------------------------------------
echo "[1] run_tests.sh completo com -np 1"
for t in 1 4; do
    echo "--- OMP_NUM_THREADS=$t"
    if OMP_NUM_THREADS="$t" SIM="timeout -k 5 $MPI_TIMEOUT $MPIRUN -np 1 $MPI_REL" "$ROOT/tests/run_tests.sh" > "$TMP/rt.log" 2>&1; then
        ok "run_tests.sh, P=1 T=$t ($(tail -1 "$TMP/rt.log"))"
    else
        grep -E 'FALHA|Resultado' "$TMP/rt.log" | sed 's/^/        /'
        bad "run_tests.sh, P=1 T=$t"
    fi
done

# ------------------------------------------------------------------
echo "[2] Matriz P x T x halo contra o oraculo"
# especificações "largura x altura : gerações"; a altura usa P quando é "P" ou "P+1"
SPECS="64x64:10 97x61:37 1x16:9 2x9:9 3x7:9 50xP:12 50xP+1:12 200x3:25"
matrix_total=0; matrix_bad=0
for spec in $SPECS; do
    dims=${spec%%:*}; gens=${spec##*:}
    w=${dims%%x*}; hs=${dims##*x}
    for p in 1 2 3 4; do
        case "$hs" in
            P)   h=$p ;;
            P+1) h=$((p + 1)) ;;
            *)   h=$hs ;;
        esac
        [ "$h" -lt "$p" ] && continue          # h < P é erro de uso, testado em [5]
        in="$TMP/m_${w}x${h}.bin"; ref="$TMP/m_${w}x${h}_${gens}.ref"
        if [ ! -s "$ref" ]; then
            "$B/gen_soup" -n "$w" -H "$h" -d 0.4 -s $((w * 7 + h)) -o "$in" >/dev/null 2>&1 \
                && "$B/life_ref" "$in" "$ref" "$gens" >/dev/null 2>&1 \
                || { bad "fixture ${w}x${h}"; continue; }
        fi
        for t in 1 2 4; do
            for halo in overlap sendrecv; do
                matrix_total=$((matrix_total + 1))
                rm -f "$TMP/out.bin"
                if ! mpi "$p" "$t" "$halo" "$in" "$TMP/out.bin" "$gens"; then
                    matrix_bad=$((matrix_bad + 1))
                    echo "        falhou: ${w}x${h} P=$p T=$t $halo: $(head -c 200 "$TMP/stderr")"
                elif ! "$B/gridcmp" -q "$ref" "$TMP/out.bin"; then
                    matrix_bad=$((matrix_bad + 1))
                    echo "        diverge do oraculo: ${w}x${h} $gens ger. P=$p T=$t $halo"
                fi
            done
        done
    done
done
[ "$matrix_bad" = 0 ] && ok "$matrix_total execucoes identicas ao oraculo" \
                      || bad "matriz: $matrix_bad de $matrix_total com falha"

# ------------------------------------------------------------------
echo "[3] Contrato TIMING"
for pt in 1:1 3:2; do
    p=${pt%%:*}; t=${pt##*:}
    if OMP_NUM_THREADS="$t" SIM="timeout -k 5 $MPI_TIMEOUT $MPIRUN -np $p $MPI_REL" "$ROOT/tests/test_timing.sh" > "$TMP/tt.log" 2>&1; then
        ok "test_timing.sh, P=$p T=$t"
    else
        grep -E 'FALHA' "$TMP/tt.log" | sed 's/^/        /'
        bad "test_timing.sh, P=$p T=$t"
    fi
done

"$B/gen_soup" -n 100 -H 60 -d 0.35 -s 11 -o "$TMP/soup.bin" 2>/dev/null
# timing_case <descricao> <P> <T> <halo> <K> <entrada> <geracoes> [chave=valor ...]
timing_case() {
    local desc="$1" p="$2" t="$3" halo="$4" k="$5" in="$6" gens="$7"; shift 7
    rm -f "$TMP/out.bin" "$TMP/ref.bin"
    "$B/life_ref" "$in" "$TMP/ref.bin" "$gens" >/dev/null 2>&1
    if ! LIFE_REDUCE_EVERY="$k" mpi "$p" "$t" "$halo" "$in" "$TMP/out.bin" "$gens"; then
        bad "$desc (falhou: $(head -c 200 "$TMP/stderr"))"; return
    fi
    if ! "$B/gridcmp" -q "$TMP/ref.bin" "$TMP/out.bin"; then
        bad "$desc: grade diverge do oraculo"; return
    fi
    if msg=$(python3 "$ROOT/tools/timing_lib.py" "$TMP/stderr" "$@" 2>&1 >/dev/null); then
        ok "$desc"
    else
        bad "$desc: $msg"
    fi
}
timing_case "procs/threads/halo reportados (P=3 T=2 overlap)" 3 2 overlap 0 "$TMP/soup.bin" 10 \
    version=mpi_omp procs=3 threads=2 halo=overlap gens_run=10 reductions=1
timing_case "procs/threads/halo reportados (P=2 T=4 sendrecv)" 2 4 sendrecv 0 "$TMP/soup.bin" 10 \
    version=mpi_omp procs=2 threads=4 halo=sendrecv
if grep -Eq ' comm_ms=[0-9]+\.[0-9]+ ' "$TMP/stderr"; then ok "comm_ms presente no TIMING"
else bad "comm_ms ausente no TIMING"; fi
if [ "$(grep -c '^TIMING ' "$TMP/stderr")" = 1 ] && [ "$(wc -l < "$TMP/stdout")" = 1 ]; then
    ok "so o rank 0 imprime (1 linha TIMING, 1 linha checksum)"
else
    bad "mais de um rank imprimiu"
fi

# ------------------------------------------------------------------
echo "[4] LIFE_REDUCE_EVERY e extincao antecipada (P=3, T=2)"
printf 'x = 3, y = 1\nobo!\n' > "$TMP/two.rle"
"$B/rle2grid" -g 64x48 -p 10,20 "$TMP/two.rle" "$TMP/few.bin" 2>/dev/null
timing_case "gens=0: saida igual a entrada" 3 2 overlap 0 "$TMP/soup.bin" 0 \
    gens=0 gens_run=0 reductions=0
timing_case "extincao com K=1: para na 1a geracao" 3 2 overlap 1 "$TMP/few.bin" 100 \
    gens_run=1 reductions=1 pop=0
timing_case "extincao com K=3: so detecta na 3a geracao" 3 2 sendrecv 3 "$TMP/few.bin" 100 \
    gens_run=3 reductions=1 pop=0
timing_case "extincao com K=0: roda todas as geracoes" 3 2 overlap 0 "$TMP/few.bin" 100 \
    gens_run=100 reductions=1 pop=0
timing_case "K=7 em 20 geracoes: 3 reducoes" 3 2 overlap 7 "$TMP/soup.bin" 20 \
    gens_run=20 reductions=3
timing_case "K=5 em 20 geracoes: 4 reducoes (ultima coincide)" 3 2 sendrecv 5 "$TMP/soup.bin" 20 \
    gens_run=20 reductions=4

# ------------------------------------------------------------------
echo "[5] Erros de uso, ambiente por rank e threads reais"
# expect_reject <descricao> <codigo> <trecho da mensagem> <P> <halo> <args...>
# Exige o código de saída EXATO e a mensagem do programa: timeout (124/137) ou
# falha do lançador não passam por "erro esperado".
expect_reject() {
    local desc="$1" code="$2" msg="$3" p="$4" halo="$5"; shift 5
    mpi "$p" 1 "$halo" "$@"
    local st=$?
    if [ "$st" = 124 ] || [ "$st" = 137 ]; then
        bad "$desc: timeout (exit $st)"
    elif [ "$st" != "$code" ]; then
        bad "$desc: exit $st, esperado $code ($(head -c 200 "$TMP/stderr"))"
    elif ! grep -q -- "$msg" "$TMP/stderr"; then
        bad "$desc: mensagem '$msg' ausente ($(head -c 200 "$TMP/stderr"))"
    else
        ok "$desc"
    fi
}
"$B/gen_soup" -n 10 -H 3 -d 0.5 -s 1 -o "$TMP/h3.bin" 2>/dev/null
expect_reject "h=3 com P=4 => exit 1 com erro claro" 1 "menor que o numero de processos" \
    4 overlap "$TMP/h3.bin" "$TMP/out.bin" 1
expect_reject "LIFE_HALO invalido => exit 2" 2 "LIFE_HALO desconhecido" \
    2 nao_existe "$TMP/soup.bin" "$TMP/out.bin" 1
expect_reject "geracoes '10x' => exit 2" 2 "geracoes deve ser" \
    2 overlap "$TMP/soup.bin" "$TMP/out.bin" 10x
LIFE_REDUCE_EVERY= expect_reject "LIFE_REDUCE_EVERY vazio => exit 2" 2 "LIFE_REDUCE_EVERY deve ser" \
    2 overlap "$TMP/soup.bin" "$TMP/out.bin" 10
expect_reject "numero errado de argumentos => exit 2" 2 "uso:" \
    2 overlap "$TMP/soup.bin" "$TMP/out.bin"
expect_reject "entrada inexistente => exit 1" 1 "nao_existe.bin:" \
    2 overlap "$TMP/nao_existe.bin" "$TMP/out.bin" 1
# (o mpirun acrescenta o próprio aviso de "exit code" ao stderr; conta só a mensagem do programa)
n=$(grep -c "nao_existe.bin:" "$TMP/stderr")
if [ "$n" = 1 ]; then ok "erro impresso uma vez so (rank 0)"
else bad "erro impresso $n vezes"; fi

# Threads reais: OMP_THREAD_LIMIT=1 limita a equipe; o TIMING não pode dizer 4.
OMP_THREAD_LIMIT=1 timing_case "OMP_NUM_THREADS=4 com OMP_THREAD_LIMIT=1 => threads=1" \
    2 4 overlap 0 "$TMP/soup.bin" 5 threads=1

# Ambiente diferente por rank (MPMD do Open MPI, "-x VAR=valor ... : ..."): vale
# o do rank 0, sem travar. Rank 0 com K=1 e os outros com K=0 => extinção vista
# na 1ª geração. Sem a configuração centralizada os ranks entrariam em
# Allreduce diferentes e o teste daria timeout.
if "${MPIRUN_CMD[0]}" --version 2>/dev/null | grep -q "Open MPI"; then
    rm -f "$TMP/out.bin"
    if OMP_NUM_THREADS=1 timeout -k 5 "$MPI_TIMEOUT" "${MPIRUN_CMD[@]}" \
            -np 1 -x LIFE_REDUCE_EVERY=1 -x LIFE_HALO=sendrecv "$MPI_BIN" "$TMP/few.bin" "$TMP/out.bin" 100 : \
            -np 2 -x LIFE_REDUCE_EVERY=0 -x LIFE_HALO=overlap  "$MPI_BIN" "$TMP/few.bin" "$TMP/out.bin" 100 \
            >"$TMP/stdout" 2>"$TMP/stderr" \
        && python3 "$ROOT/tools/timing_lib.py" "$TMP/stderr" procs=3 reduce_every=1 halo=sendrecv gens_run=1 \
            >/dev/null 2>&1; then
        ok "ambiente diferente por rank: vale o do rank 0, sem travar"
    else
        bad "ambiente diferente por rank: $(head -c 300 "$TMP/stderr")"
    fi
    if OMP_NUM_THREADS=1 timeout -k 5 "$MPI_TIMEOUT" "${MPIRUN_CMD[@]}" \
            -np 1 "$MPI_BIN" "$TMP/soup.bin" "$TMP/out.bin" 5 : \
            -np 1 -x LIFE_HALO=nao_existe "$MPI_BIN" "$TMP/soup.bin" "$TMP/out.bin" 5 \
            >"$TMP/stdout" 2>"$TMP/stderr"; then
        ok "LIFE_HALO invalido so num rank != 0 e ignorado (vale o do rank 0)"
    else
        bad "LIFE_HALO invalido num rank != 0: exit $? $(head -c 200 "$TMP/stderr")"
    fi
else
    echo "  (pulado: teste de ambiente por rank usa a sintaxe MPMD do Open MPI)"
fi

# ------------------------------------------------------------------
echo "[6] Validacao contra a life_seq (P=4, T=2)"
if OMP_NUM_THREADS=2 "$ROOT/tests/validate.sh" ./bin/life_seq "timeout -k 5 $MPI_TIMEOUT $MPIRUN -np 4 $MPI_REL" 100 127 1000 1023 \
        > "$TMP/val.log" 2>&1; then
    ok "validate.sh 127, 1000, 1023 identicos a sequencial"
else
    sed 's/^/        /' "$TMP/val.log"
    bad "validate.sh"
fi

echo
echo "Resultado (test_mpi): $pass ok, $fail falha(s)"
[ "$fail" -eq 0 ]
