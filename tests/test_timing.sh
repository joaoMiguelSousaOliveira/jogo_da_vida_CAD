#!/usr/bin/env bash
# Verifica o contrato de medição (include/timing.h) de um simulador.
#
# Uso:
#   tests/test_timing.sh                              # testa bin/life_seq
#   SIM="./bin/life_cuda" tests/test_timing.sh
#   SIM="mpirun -np 4 ./bin/life_mpi_omp" tests/test_timing.sh
#
# Confere: stdout só com "checksum <hex>", exatamente uma linha TIMING no
# stderr com todos os campos obrigatórios coerentes, e que w/h/gens batem
# com a entrada (inclusive o caso de 0 gerações).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
B="$ROOT/bin"
SIM="${SIM:-$B/life_seq}"
read -ra SIMCMD <<< "$SIM"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

pass=0; fail=0
ok()  { pass=$((pass + 1)); printf '  ok    %s\n' "$1"; }
bad() { fail=$((fail + 1)); printf '  FALHA %s\n' "$1"; }

echo "Simulador: $SIM"
"$B/gen_soup" -n 100 -H 60 -d 0.35 -s 7 -o "$TMP/in.bin" 2>/dev/null

# check_run <descricao> <geracoes> [chave=valor ...]
check_run() {
    local desc="$1" gens="$2"; shift 2
    if ! "${SIMCMD[@]}" "$TMP/in.bin" "$TMP/out.bin" "$gens" >"$TMP/stdout" 2>"$TMP/stderr"; then
        bad "$desc (simulador falhou: $(head -c 200 "$TMP/stderr"))"; return
    fi
    if [ "$(wc -l < "$TMP/stdout")" -ne 1 ] || ! grep -Eq '^checksum [0-9a-f]{16}$' "$TMP/stdout"; then
        bad "$desc: stdout deve ter só a linha 'checksum <hex>'"; return
    fi
    if msg=$(python3 "$ROOT/tools/timing_lib.py" "$TMP/stderr" "$@" 2>&1 >/dev/null); then
        ok "$desc"
    else
        bad "$desc: $msg"
    fi
}

check_run "TIMING valido (100x60, 10 geracoes)" 10 w=100 h=60 gens=10 gens_run=10
check_run "TIMING valido com 0 geracoes"         0  w=100 h=60 gens=0  gens_run=0

echo
echo "Resultado: $pass ok, $fail falha(s)"
[ "$fail" -eq 0 ]
