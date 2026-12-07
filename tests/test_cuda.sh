#!/usr/bin/env bash
# Testes específicos da versão CUDA (bin/life_cuda), para as duas variantes.
#
# Uso:
#   tests/test_cuda.sh              # basic e tiled
#   VARIANTS=tiled tests/test_cuda.sh
#
# Para cada variante roda:
#   - tests/run_tests.sh   (corretude contra padrões e o oráculo)
#   - tests/test_timing.sh (contrato TIMING)
#   - casos próprios da CUDA: version/procs/threads/gpu/cc no TIMING,
#     gens=0, extinção antecipada com LIFE_REDUCE_EVERY e contagem de
#     readbacks, sempre comparando a grade com o oráculo (bin/life_ref).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
B="$ROOT/bin"
CUDA="$B/life_cuda"
VARIANTS="${VARIANTS:-basic tiled}"

if [ ! -x "$CUDA" ]; then
    echo "bin/life_cuda nao encontrado: rode 'make cuda'" >&2
    exit 2
fi

# Um LIFE_REDUCE_EVERY herdado do ambiente (vazio ou inválido num script de job)
# faria o simulador sair com erro de uso em testes que não têm nada a ver com
# ele. Os casos que precisam de um valor passam o seu explicitamente.
unset LIFE_REDUCE_EVERY

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

pass=0; fail=0
ok()  { pass=$((pass + 1)); printf '  ok    %s\n' "$1"; }
bad() { fail=$((fail + 1)); printf '  FALHA %s\n' "$1"; }

# Entradas fixas.
#   few.bin   2 células isoladas em 64x48: extinção já na 1ª geração
#   soup.bin  sopa 100x60 que NÃO se extingue nas gerações testadas
printf 'x = 3, y = 1\nobo!\n' > "$TMP/two.rle"
"$B/rle2grid" -g 64x48 -p 10,10 "$TMP/two.rle" "$TMP/few.bin" 2>/dev/null
"$B/gen_soup" -n 100 -H 60 -d 0.35 -s 11 -o "$TMP/soup.bin" 2>/dev/null

# case_run <descricao> <variante> <REDUCE_EVERY> <entrada> <geracoes> [chave=valor ...]
# Roda a CUDA, confere a grade com o oráculo e os campos do TIMING.
case_run() {
    local desc="$1" var="$2" k="$3" in="$4" gens="$5"; shift 5
    rm -f "$TMP/out.bin" "$TMP/ref.bin"
    if ! "$B/life_ref" "$in" "$TMP/ref.bin" "$gens" >/dev/null 2>&1; then
        bad "$desc (oraculo falhou)"; return
    fi
    if ! LIFE_REDUCE_EVERY="$k" "$CUDA" "$in" "$TMP/out.bin" "$gens" "$var" \
            >"$TMP/stdout" 2>"$TMP/stderr"; then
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

for var in $VARIANTS; do
    echo "===================== variante: $var ====================="
    LIFE_VARIANT="$var" SIM="$CUDA" "$ROOT/tests/run_tests.sh" || fail=$((fail + 1))
    echo
    LIFE_VARIANT="$var" SIM="$CUDA" "$ROOT/tests/test_timing.sh" || fail=$((fail + 1))
    echo
    echo "[cuda] contrato e casos especificos ($var)"

    case_run "campos do contrato (version, procs, threads, variant, gpu, cc)" \
        "$var" 0 "$TMP/soup.bin" 10 \
        "version=cuda_$var" procs=1 threads=1 "variant=$var" gens=10 gens_run=10 readbacks=1
    if grep -Eq ' gpu=[A-Za-z0-9._-]+ ' "$TMP/stderr" && grep -Eq ' cc=[0-9]+\.[0-9]+ ' "$TMP/stderr"; then
        ok "gpu e cc presentes no TIMING ($(grep -o 'gpu=[^ ]*' "$TMP/stderr"))"
    else
        bad "gpu/cc ausentes ou mal formatados no TIMING"
    fi

    # gens=0: nenhuma geração, nenhuma leitura da população, saída == entrada.
    case_run "gens=0: saida igual a entrada" "$var" 0 "$TMP/soup.bin" 0 \
        gens=0 gens_run=0 readbacks=0
    case_run "gens=0 com LIFE_REDUCE_EVERY=1" "$var" 1 "$TMP/few.bin" 0 \
        gens=0 gens_run=0 readbacks=0

    # Extinção: as 2 células morrem na 1ª geração.
    case_run "extincao com K=1: para na 1a geracao" "$var" 1 "$TMP/few.bin" 100 \
        gens=100 gens_run=1 readbacks=1 pop=0
    case_run "extincao com K=3: so detecta na 3a geracao" "$var" 3 "$TMP/few.bin" 100 \
        gens=100 gens_run=3 readbacks=1 pop=0
    case_run "extincao com K=0: roda todas as geracoes" "$var" 0 "$TMP/few.bin" 100 \
        gens=100 gens_run=100 readbacks=1 pop=0
    case_run "extincao com 1 geracao pedida (ultima = checagem)" "$var" 1 "$TMP/few.bin" 1 \
        gens=1 gens_run=1 readbacks=1 pop=0

    # Sem extinção: K=7 em 20 gerações conta em 7, 14 e na última (20).
    case_run "K=7 em 20 geracoes sem extincao: 3 readbacks" "$var" 7 "$TMP/soup.bin" 20 \
        gens=20 gens_run=20 readbacks=3
    # K múltiplo de gens: a última geração também é checagem, conta 1 vez só.
    case_run "K=5 em 20 geracoes: 4 readbacks (ultima coincide)" "$var" 5 "$TMP/soup.bin" 20 \
        gens=20 gens_run=20 readbacks=4
    echo
done

# Erros de uso (independem da variante).
echo "[cuda] erros de uso"
"$CUDA" "$TMP/soup.bin" "$TMP/out.bin" 10 nao_existe >/dev/null 2>&1; [ $? -eq 2 ] \
    && ok "variante desconhecida => exit 2" || bad "variante desconhecida"
"$CUDA" "$TMP/soup.bin" "$TMP/out.bin" "" >/dev/null 2>&1; [ $? -eq 2 ] \
    && ok "geracoes vazia => exit 2" || bad "geracoes vazia aceita"
"$CUDA" "$TMP/soup.bin" "$TMP/out.bin" 10x >/dev/null 2>&1; [ $? -eq 2 ] \
    && ok "geracoes '10x' => exit 2" || bad "geracoes '10x' aceita"
LIFE_REDUCE_EVERY=abc "$CUDA" "$TMP/soup.bin" "$TMP/out.bin" 10 >/dev/null 2>&1; [ $? -eq 2 ] \
    && ok "LIFE_REDUCE_EVERY invalido => exit 2" || bad "LIFE_REDUCE_EVERY invalido aceito"
LIFE_REDUCE_EVERY= "$CUDA" "$TMP/soup.bin" "$TMP/out.bin" 10 >/dev/null 2>&1; [ $? -eq 2 ] \
    && ok "LIFE_REDUCE_EVERY vazio => exit 2" || bad "LIFE_REDUCE_EVERY vazio aceito"

# Altura acima do limite da CUDA (65535*8 = 524280 linhas): arquivo esparso
# de 1 coluna x 524288 linhas (512 KiB). A 1ª célula vale 2 (inválida): se a
# CUDA lesse a grade inteira antes de checar a altura, o erro seria "valor de
# célula inválido" e não "excede o limite". Assim o teste distingue a recusa
# pelo cabeçalho de uma regressão para a checagem depois da leitura.
python3 - "$TMP/tall.bin" <<'EOF'
import struct, sys
with open(sys.argv[1], "wb") as f:
    f.write(struct.pack("<ii", 1, 524288))
    f.write(b"\x02")
    f.truncate(8 + 524288)
EOF
if out=$("$CUDA" "$TMP/tall.bin" "$TMP/out.bin" 1 2>&1 >/dev/null); [ $? -eq 1 ] \
        && grep -q "excede o limite" <<< "$out"; then
    ok "altura 524288 > limite => recusada pelo cabecalho, sem ler as celulas"
else
    bad "altura acima do limite: $out"
fi

echo
echo "Resultado (test_cuda): $pass ok, $fail falha(s)"
[ "$fail" -eq 0 ]
