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
#   [5] erros de uso: h < P, LIFE_HALO inválido, argumentos inválidos.
#   [6] tests/validate.sh contra a life_seq em grades maiores.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
B="$ROOT/bin"
MPI_BIN="$B/life_mpi_omp"
# --oversubscribe: P x T pode passar do número de núcleos da máquina de teste.
# --bind-to none: com várias threads por rank, o bind padrão do Open MPI
# (1 núcleo por rank) empilharia todas as threads no mesmo núcleo.
MPIRUN="${MPIRUN:-mpirun --oversubscribe --bind-to none}"
read -ra MPIRUN_CMD <<< "$MPIRUN"

if [ ! -x "$MPI_BIN" ]; then
    echo "bin/life_mpi_omp nao encontrado: rode 'make mpi'" >&2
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
    if OMP_NUM_THREADS="$t" SIM="timeout -k 5 $MPI_TIMEOUT $MPIRUN -np 1 $MPI_BIN" "$ROOT/tests/run_tests.sh" > "$TMP/rt.log" 2>&1; then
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
    if OMP_NUM_THREADS="$t" SIM="timeout -k 5 $MPI_TIMEOUT $MPIRUN -np $p $MPI_BIN" "$ROOT/tests/test_timing.sh" > "$TMP/tt.log" 2>&1; then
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
echo "[5] Erros de uso"
"$B/gen_soup" -n 10 -H 3 -d 0.5 -s 1 -o "$TMP/h3.bin" 2>/dev/null
if ! mpi 4 1 overlap "$TMP/h3.bin" "$TMP/out.bin" 1 && grep -q "menor que o numero de processos" "$TMP/stderr"; then
    ok "h=3 com P=4 => erro claro"
else
    bad "h < P: $(head -c 200 "$TMP/stderr")"
fi
if ! mpi 2 1 nao_existe "$TMP/soup.bin" "$TMP/out.bin" 1 && grep -q "LIFE_HALO" "$TMP/stderr"; then
    ok "LIFE_HALO invalido => erro"
else bad "LIFE_HALO invalido aceito"; fi
if ! mpi 2 1 overlap "$TMP/soup.bin" "$TMP/out.bin" 10x; then ok "geracoes '10x' => erro"
else bad "geracoes '10x' aceita"; fi
if ! LIFE_REDUCE_EVERY= mpi 2 1 overlap "$TMP/soup.bin" "$TMP/out.bin" 10; then ok "LIFE_REDUCE_EVERY vazio => erro"
else bad "LIFE_REDUCE_EVERY vazio aceito"; fi
if ! mpi 2 1 overlap "$TMP/nao_existe.bin" "$TMP/out.bin" 1 && grep -q "nao_existe.bin" "$TMP/stderr"; then
    ok "entrada inexistente => erro"
else bad "entrada inexistente"; fi
# (o mpirun acrescenta o próprio aviso de "exit code" ao stderr; conta só a mensagem do programa)
n=$(grep -c "nao_existe.bin:" "$TMP/stderr")
if [ "$n" = 1 ]; then ok "erro impresso uma vez so (rank 0)"
else bad "erro impresso $n vezes"; fi

# ------------------------------------------------------------------
echo "[6] Validacao contra a life_seq (P=4, T=2)"
if OMP_NUM_THREADS=2 "$ROOT/tests/validate.sh" "$B/life_seq" "timeout -k 5 $MPI_TIMEOUT $MPIRUN -np 4 $MPI_BIN" 100 127 1000 1023 \
        > "$TMP/val.log" 2>&1; then
    ok "validate.sh 127, 1000, 1023 identicos a sequencial"
else
    sed 's/^/        /' "$TMP/val.log"
    bad "validate.sh"
fi

echo
echo "Resultado (test_mpi): $pass ok, $fail falha(s)"
[ "$fail" -eq 0 ]
