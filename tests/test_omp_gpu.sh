#!/usr/bin/env bash
# Testes da versão OpenMP em GPU (bin/life_omp_gpu).
#
# Uso:  tests/test_omp_gpu.sh
#
# Roda:
#   [1] tests/run_tests.sh (corretude contra padrões e o oráculo)
#   [2] tests/test_timing.sh (contrato TIMING)
#   [3] casos próprios: campos do TIMING, gens=0, extinção antecipada com
#       LIFE_REDUCE_EVERY e número de readbacks, comparando com o oráculo
#   [4] sem fallback silencioso: com o offload desligado o programa recusa
#       rodar em vez de calcular na CPU
#   [5] erros de uso e validate.sh contra a life_seq
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 2
B="$ROOT/bin"
GPU="$B/life_omp_gpu"

if [ ! -x "$GPU" ]; then
    echo "bin/life_omp_gpu nao encontrado: rode 'make omp-gpu'" >&2
    exit 2
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

pass=0; fail=0
ok()  { pass=$((pass + 1)); printf '  ok    %s\n' "$1"; }
bad() { fail=$((fail + 1)); printf '  FALHA %s\n' "$1"; }

# Exige o offload: se o runtime não achar a GPU, falha em vez de usar o host.
export OMP_TARGET_OFFLOAD=MANDATORY
# Um LIFE_REDUCE_EVERY herdado do ambiente (vazio ou inválido num script de job)
# faria o simulador sair com erro de uso em testes que não têm nada a ver com
# ele. Os casos que precisam de um valor passam o seu explicitamente.
unset LIFE_REDUCE_EVERY

echo "[1] run_tests.sh"
if SIM="./bin/life_omp_gpu" "$ROOT/tests/run_tests.sh" > "$TMP/rt.log" 2>&1; then
    ok "run_tests.sh ($(tail -1 "$TMP/rt.log"))"
else
    grep -E 'FALHA|Resultado' "$TMP/rt.log" | sed 's/^/        /'
    bad "run_tests.sh"
fi

echo "[2] test_timing.sh"
if SIM="./bin/life_omp_gpu" "$ROOT/tests/test_timing.sh" > "$TMP/tt.log" 2>&1; then
    ok "test_timing.sh"
else
    grep -E 'FALHA' "$TMP/tt.log" | sed 's/^/        /'
    bad "test_timing.sh"
fi

echo "[3] Contrato e casos especificos"
printf 'x = 3, y = 1\nobo!\n' > "$TMP/two.rle"
"$B/rle2grid" -g 64x48 -p 10,10 "$TMP/two.rle" "$TMP/few.bin" 2>/dev/null
"$B/gen_soup" -n 100 -H 60 -d 0.35 -s 11 -o "$TMP/soup.bin" 2>/dev/null

# case_run <descricao> <K> <entrada> <geracoes> [chave=valor ...]
case_run() {
    local desc="$1" k="$2" in="$3" gens="$4"; shift 4
    rm -f "$TMP/out.bin" "$TMP/ref.bin"
    if ! "$B/life_ref" "$in" "$TMP/ref.bin" "$gens" >/dev/null 2>&1; then
        bad "$desc (oraculo falhou)"; return
    fi
    if ! LIFE_REDUCE_EVERY="$k" "$GPU" "$in" "$TMP/out.bin" "$gens" >"$TMP/stdout" 2>"$TMP/stderr"; then
        bad "$desc (simulador falhou: $(head -c 200 "$TMP/stderr"))"; return
    fi
    if ! "$B/gridcmp" -q "$TMP/ref.bin" "$TMP/out.bin"; then
        bad "$desc: grade diverge do oraculo"; return
    fi
    local want; want=$("$B/gridsum" "$TMP/ref.bin" | cut -d' ' -f1)
    if ! grep -q "^checksum $want\$" "$TMP/stdout"; then
        bad "$desc: checksum do stdout ($(cat "$TMP/stdout")) != $want"; return
    fi
    if msg=$(python3 "$ROOT/tools/timing_lib.py" "$TMP/stderr" "$@" 2>&1 >/dev/null); then
        ok "$desc"
    else
        bad "$desc: $msg"
    fi
}

case_run "campos do contrato (version, procs, threads, offload)" 0 "$TMP/soup.bin" 10 \
    version=omp_gpu procs=1 threads=1 offload=gpu gens=10 gens_run=10 readbacks=1
# gens=0: nada vai para a GPU (sem alocar, copiar nem aquecer), então as três
# medições do dispositivo são exatamente 0.
case_run "gens=0: saida igual a entrada, sem trabalho na GPU" 0 "$TMP/soup.bin" 0 \
    gens_run=0 readbacks=0 h2d_ms=0 compute_ms=0 d2h_ms=0
case_run "extincao com K=1: para na 1a geracao" 1 "$TMP/few.bin" 100 gens_run=1 readbacks=1 pop=0
case_run "extincao com K=3: so detecta na 3a geracao" 3 "$TMP/few.bin" 100 gens_run=3 readbacks=1 pop=0
case_run "extincao com K=0: roda todas as geracoes" 0 "$TMP/few.bin" 100 gens_run=100 readbacks=1 pop=0
case_run "K=7 em 20 geracoes: 3 readbacks" 7 "$TMP/soup.bin" 20 gens_run=20 readbacks=3
case_run "K=5 em 20 geracoes: 4 readbacks (ultima coincide)" 5 "$TMP/soup.bin" 20 gens_run=20 readbacks=4

echo "[4] Sem fallback silencioso"
# Com o offload desligado não há dispositivo: o programa tem de recusar
# (exit 1, com mensagem) em vez de rodar na CPU e reportar como GPU.
OMP_TARGET_OFFLOAD=DISABLED "$GPU" "$TMP/soup.bin" "$TMP/out.bin" 5 >"$TMP/stdout" 2>"$TMP/stderr"
st=$?
if [ "$st" = 1 ] && grep -q "abortando para nao medir a CPU" "$TMP/stderr" && [ ! -s "$TMP/stdout" ]; then
    ok "OMP_TARGET_OFFLOAD=DISABLED => recusa (exit 1), sem checksum"
else
    bad "offload desligado: exit $st, stderr: $(head -c 200 "$TMP/stderr")"
fi

# Mesmo com gens=0 (que não usa a GPU), o binário não pode rodar sem ela.
OMP_TARGET_OFFLOAD=DISABLED "$GPU" "$TMP/soup.bin" "$TMP/out.bin" 0 >"$TMP/stdout" 2>"$TMP/stderr"
st=$?
if [ "$st" = 1 ] && grep -q "abortando para nao medir a CPU" "$TMP/stderr" && [ ! -s "$TMP/stdout" ]; then
    ok "OMP_TARGET_OFFLOAD=DISABLED com gens=0 => tambem recusa"
else
    bad "offload desligado com gens=0: exit $st, stderr: $(head -c 200 "$TMP/stderr")"
fi

echo "[5] Erros de uso e validacao contra a life_seq"
# expect_exit <descricao> <codigo> <trecho da mensagem> <comando...>
expect_exit() {
    local desc="$1" code="$2" msg="$3"; shift 3
    "$@" >/dev/null 2>"$TMP/stderr"
    local st=$?
    if [ "$st" = "$code" ] && grep -q -- "$msg" "$TMP/stderr"; then ok "$desc"
    else bad "$desc: exit $st ($(head -c 200 "$TMP/stderr"))"; fi
}
expect_exit "geracoes '10x' => exit 2" 2 "geracoes deve ser" "$GPU" "$TMP/soup.bin" "$TMP/out.bin" 10x
expect_exit "numero errado de argumentos => exit 2" 2 "uso:" "$GPU" "$TMP/soup.bin" "$TMP/out.bin"
expect_exit "LIFE_REDUCE_EVERY vazio => exit 2" 2 "LIFE_REDUCE_EVERY deve ser" \
    env LIFE_REDUCE_EVERY= "$GPU" "$TMP/soup.bin" "$TMP/out.bin" 10
expect_exit "entrada inexistente => exit 1" 1 "nao_existe.bin" "$GPU" "$TMP/nao_existe.bin" "$TMP/out.bin" 1

if "$ROOT/tests/validate.sh" ./bin/life_seq ./bin/life_omp_gpu 100 127 1000 1023 4096 > "$TMP/val.log" 2>&1; then
    ok "validate.sh 127, 1000, 1023, 4096 identicos a sequencial"
else
    sed 's/^/        /' "$TMP/val.log"
    bad "validate.sh"
fi

echo
echo "Resultado (test_omp_gpu): $pass ok, $fail falha(s)"
[ "$fail" -eq 0 ]
