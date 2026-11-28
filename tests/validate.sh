#!/usr/bin/env bash
# Validação cruzada: uma versão só é considerada pronta se a grade final for
# idêntica bit a bit à da versão sequencial (decisão da 2ª reunião).
#
# Uso:
#   tests/validate.sh "<referencia>" "<candidata>" [geracoes] [tamanhos...]
#
# Exemplos:
#   tests/validate.sh ./bin/life_seq "mpirun -np 4 ./bin/life_mpi" 100 1024 4096
#   OMP_NUM_THREADS=8 tests/validate.sh ./bin/life_seq ./bin/life_cuda 500
#
# Ambos os comandos seguem a interface:  <cmd> <entrada.bin> <saida.bin> <geracoes>
# As entradas são sopas geradas por gen_soup (d = 0.35, semente 42); tamanhos
# já existentes em data/soup_<N>.bin são reaproveitados.

set -uo pipefail
if [ $# -lt 2 ]; then
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
B="$ROOT/bin"
read -ra REF  <<< "$1"
read -ra CAND <<< "$2"
GENS="${3:-100}"
shift $(( $# >= 3 ? 3 : 2 ))
SIZES=("$@")
[ ${#SIZES[@]} -eq 0 ] && SIZES=(127 512 1024)

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
status=0

printf '%-8s %-6s %-18s %-18s %s\n' "N" "ger." "checksum ref" "checksum cand" "resultado"
for n in "${SIZES[@]}"; do
    in="$ROOT/data/soup_${n}.bin"
    if [ ! -f "$in" ]; then
        in="$TMP/soup_${n}.bin"
        "$B/gen_soup" -n "$n" -d 0.35 -s 42 -o "$in" 2>/dev/null
    fi
    if ! "${REF[@]}" "$in" "$TMP/ref.bin" "$GENS" > "$TMP/ref.log" 2>&1; then
        echo "referencia falhou em N=$n:"; cat "$TMP/ref.log"; status=1; continue
    fi
    if ! "${CAND[@]}" "$in" "$TMP/cand.bin" "$GENS" > "$TMP/cand.log" 2>&1; then
        echo "candidata falhou em N=$n:"; cat "$TMP/cand.log"; status=1; continue
    fi
    cr=$("$B/gridsum" "$TMP/ref.bin"  | cut -d' ' -f1)
    cc=$("$B/gridsum" "$TMP/cand.bin" | cut -d' ' -f1)
    if "$B/gridcmp" -q "$TMP/ref.bin" "$TMP/cand.bin"; then
        res="IDENTICOS"
    else
        res="DIFERENTES"; status=1
        "$B/gridcmp" -n 5 "$TMP/ref.bin" "$TMP/cand.bin" | sed 's/^/    /'
    fi
    printf '%-8s %-6s %-18s %-18s %s\n' "$n" "$GENS" "$cr" "$cc" "$res"
done
exit $status
