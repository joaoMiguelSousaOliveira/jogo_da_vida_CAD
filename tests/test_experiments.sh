#!/usr/bin/env bash
# Testes do script de experimentos (tools/run_experiments.py).
#
# Uso:  tests/test_experiments.sh        (precisa de make e make mpi; GPU opcional)
#
#   [1] matriz --quick das suítes strong e weak (e gpu, se os binários existirem):
#       termina com 0, todas as linhas com checksum_ok=1, resumo e meta.json completos
#   [2] simulador com checksum errado: a linha fica no raw.csv com checksum_ok=0,
#       fora do resumo, e o script termina com 1
#   [3] TIMING que não confere com o pedido (versão trocada, procs errado): erro
#   [4] binário ausente: erro de uso antes de rodar qualquer coisa
#   [5] execução que trava: morta no --timeout e relatada como erro
#   [6] perfis: slides corta strong 8192² e GPU 1000 gerações (sequencial em todos os N);
#       completa mede a sequencial em todos os N e gerações da GPU, rapida só em 100; opções
#       explícitas valem por cima do perfil; --nodes K: P múltiplo de K
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 2
RUN="python3 $ROOT/tools/run_experiments.py"

for b in life_seq life_mpi_omp gen_soup; do
    [ -x "bin/$b" ] || { echo "bin/$b nao encontrado: rode 'make && make mpi'" >&2; exit 2; }
done

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
REF="--ref-cache $TMP/ref.json"

pass=0; fail=0
ok()  { pass=$((pass + 1)); printf '  ok    %s\n' "$1"; }
bad() { fail=$((fail + 1)); printf '  FALHA %s\n' "$1"; }

# col <csv> <coluna>: valores da coluna, um por linha (sem o cabeçalho)
col() { python3 -c 'import csv,sys; [print(r[sys.argv[2]]) for r in csv.DictReader(open(sys.argv[1]))]' "$1" "$2"; }

SUITES="strong weak"
if [ -x bin/life_cuda ] && [ -x bin/life_omp_gpu ] && nvidia-smi >/dev/null 2>&1; then
    SUITES="strong weak gpu"
fi

echo "[1] Matriz --quick ($SUITES)"
OUT="$TMP/q"
if $RUN --quick --suite $SUITES $REF -o "$OUT" > "$TMP/q.log" 2>&1; then
    ok "termina com 0"
else
    tail -15 "$TMP/q.log" | sed 's/^/        /'
    bad "termina com 0"
fi
if [ -f "$OUT/raw.csv" ] && [ "$(col "$OUT/raw.csv" checksum_ok | sort -u)" = "1" ]; then
    ok "raw.csv: $(($(wc -l < "$OUT/raw.csv") - 1)) execuções, todas com checksum_ok=1"
else
    bad "raw.csv com checksum_ok=1 em todas as linhas"
fi
# 2 medidas por configuração no --quick: o resumo tem metade das linhas do bruto
if [ -f "$OUT/summary.csv" ] && \
   [ $(( ($(wc -l < "$OUT/raw.csv") - 1) / 2 )) -eq $(($(wc -l < "$OUT/summary.csv") - 1)) ] && \
   ! col "$OUT/summary.csv" runs | grep -qv '^2$'; then
    ok "summary.csv: uma linha por configuração, 2 medidas cada"
else
    bad "summary.csv: uma linha por configuração"
fi
for s in $SUITES; do
    if col "$OUT/summary.csv" suite | grep -qx "$s"; then ok "suíte $s presente"; else bad "suíte $s presente"; fi
done
if col "$OUT/summary.csv" version | grep -qx seq; then ok "baseline sequencial medido"; else bad "baseline sequencial medido"; fi
if python3 - "$OUT/meta.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
need = ["host", "cpu", "physical_cores_allowed", "commit", "dirty", "seed", "density",
        "inputs", "affinity", "build_make_n", "mpirun", "args"]
miss = [k for k in need if m.get(k) in (None, "")]
assert not miss, miss
assert all(len(v["sha256"]) == 64 for v in m["inputs"].values())
PY
then ok "meta.json com máquina, commit, entradas (sha256), afinidade e build"; else bad "meta.json completo"; fi
# weak: altura proporcional a P*T (trabalho por núcleo constante)
if python3 - "$OUT/summary.csv" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["suite"] == "weak"]
assert rows and all(int(r["h"]) == 64 * int(r["procs"]) * int(r["threads"]) for r in rows), rows
PY
then ok "weak: h = linhas por núcleo x P x T"; else bad "weak: h = linhas por núcleo x P x T"; fi

# Simulador falso: roda a life_seq e reescreve a saída (sem GPU).
fake() {   # fake <arquivo> <sed do stdout> <sed do stderr>
    cat > "$1" <<SH
#!/usr/bin/env bash
"$ROOT/bin/life_seq" "\$1" "\$2" "\$3" 2> >(sed '$3' >&2) | sed '$2'
wait
SH
    chmod +x "$1"
}
GPU1="--quick --suite gpu --versions omp_gpu --gpu-seq-gens $REF"

echo "[2] Checksum diferente da sequencial"
fake "$TMP/wrong.sh" 's/^checksum .*/checksum 00000000deadbeef/' 's/version=seq/version=omp_gpu/'
$RUN $GPU1 --bin omp_gpu="$TMP/wrong.sh" -o "$TMP/w" > "$TMP/w.log" 2>&1
rc=$?
if [ $rc -eq 1 ]; then ok "termina com 1"; else bad "termina com 1 (obtido $rc)"; fi
if [ "$(col "$TMP/w/raw.csv" checksum_ok | sort -u)" = "0" ]; then
    ok "linhas no raw.csv com checksum_ok=0"
else
    bad "linhas no raw.csv com checksum_ok=0"
fi
if [ "$(wc -l < "$TMP/w/summary.csv")" -eq 1 ]; then ok "fora do resumo"; else bad "fora do resumo"; fi
if grep -q 'CHECKSUM DIFERENTE' "$TMP/w.log"; then ok "relatado no log"; else bad "relatado no log"; fi

echo "[3] TIMING que não confere com o pedido"
fake "$TMP/ver.sh" 's/x/x/' 's/x/x/'          # continua dizendo version=seq
$RUN $GPU1 --bin omp_gpu="$TMP/ver.sh" -o "$TMP/v" > "$TMP/v.log" 2>&1
rc=$?
if [ $rc -eq 1 ] && grep -q 'version=seq (esperado omp_gpu)' "$TMP/v.log"; then
    ok "versão trocada vira erro"
else
    bad "versão trocada vira erro (código $rc)"
fi
# um "mpirun" que ignora -np e sobe 1 rank: procs=1 no TIMING, pedido era 2
cat > "$TMP/mpirun1" <<'SH'
#!/usr/bin/env bash
shift 2; exec "$@"
SH
chmod +x "$TMP/mpirun1"
$RUN --quick --suite strong --cores 2 $REF --mpi-launch "$TMP/mpirun1 -np {procs}" \
    -o "$TMP/p" > "$TMP/p.log" 2>&1
rc=$?
if [ $rc -eq 1 ] && grep -q 'procs=1 (esperado 2)' "$TMP/p.log"; then
    ok "número de ranks errado vira erro"
else
    bad "número de ranks errado vira erro (código $rc)"
fi

echo "[4] Binário ausente"
$RUN $GPU1 --bin omp_gpu="$TMP/nao_existe" -o "$TMP/n" > "$TMP/n.log" 2>&1
rc=$?
if [ $rc -eq 2 ] && grep -q 'nao_existe' "$TMP/n.log" && [ ! -e "$TMP/n" ]; then
    ok "erro de uso antes de rodar"
else
    bad "erro de uso antes de rodar (código $rc)"
fi

echo "[5] Timeout"
printf '#!/usr/bin/env bash\nsleep 60\n' > "$TMP/hang.sh"; chmod +x "$TMP/hang.sh"
t0=$(date +%s)
$RUN $GPU1 --gpu-sizes 256 --bin omp_gpu="$TMP/hang.sh" --timeout 1 -o "$TMP/t" > "$TMP/t.log" 2>&1
rc=$?
if [ $rc -eq 1 ] && grep -q 'passou de 1' "$TMP/t.log" && [ $(( $(date +%s) - t0 )) -lt 30 ]; then
    ok "execução travada é morta e vira erro"
else
    bad "execução travada é morta e vira erro (código $rc)"
fi

echo "[6] Perfis e baseline da GPU (--dry-run, sem rodar nada)"
dry() { $RUN --dry-run "$@" 2>&1; }
n_seq=$(dry --suite gpu | grep -c '^\[gpu\] seq ')
n_gpu=$(dry --suite gpu | grep -c '^\[gpu\] cuda_basic ')
if [ "$n_seq" -gt 0 ] && [ "$n_seq" -eq "$n_gpu" ]; then
    ok "completa: sequencial em todos os N e gerações da GPU ($n_seq configurações)"
else
    bad "completa: sequencial em todos os N e gerações (seq=$n_seq, cuda_basic=$n_gpu)"
fi
if dry --suite gpu | grep -q '^\[gpu\] seq 32768x32768 gens=1000 '; then
    ok "completa: inclui a sequencial em 32768² x 1000"
else
    bad "completa: inclui a sequencial em 32768² x 1000"
fi
s_seq=$(dry --profile slides --suite gpu | grep -c '^\[gpu\] seq ')
s_gpu=$(dry --profile slides --suite gpu | grep -c '^\[gpu\] cuda_basic ')
if [ "$s_seq" -gt 0 ] && [ "$s_seq" -eq "$s_gpu" ] && \
   dry --profile slides --suite gpu | grep -q '^\[gpu\] seq 32768x32768 gens=100 ' && \
   ! dry --profile slides --suite gpu | grep -q 'gens=1000 '; then
    ok "slides: sequencial em todos os N da GPU (até 32768²), sem 1000 gerações"
else
    bad "slides: sequencial em todos os N da GPU, sem 1000 gerações (seq=$s_seq, cuda_basic=$s_gpu)"
fi
if ! dry --profile slides --suite strong | grep -q ' 8192x8192 ' && \
   dry --profile slides --suite strong | grep -q ' 16384x16384 '; then
    ok "slides: strong em 4096² e 16384², sem 8192²"
else
    bad "slides: strong em 4096² e 16384², sem 8192²"
fi
if [ "$(dry --profile rapida --suite gpu | grep '^\[gpu\] seq ' | grep -vc 'gens=100 ')" -eq 0 ] && \
   dry --profile rapida --suite gpu | grep -q '^\[gpu\] seq .* gens=100 '; then
    ok "rapida: sequencial da GPU só em 100 gerações"
else
    bad "rapida: sequencial da GPU só em 100 gerações"
fi
if [ "$(dry --profile rapida --suite gpu --gpu-seq-gens 10 | grep '^\[gpu\] seq ' | grep -vc 'gens=10 ')" -eq 0 ]; then
    ok "opção explícita vale por cima do perfil"
else
    bad "opção explícita vale por cima do perfil"
fi
n2="$(dry --suite strong weak --nodes 2 --cores 2 4 --strong-sizes 64 --weak-width 64 --weak-rows 8)"
if [ "$(echo "$n2" | grep 'mpi_omp' | grep -cE 'P=(1|3|5|7) ')" -eq 0 ] && \
   echo "$n2" | grep -q 'weak.* P=2 T=2$' && echo "$n2" | grep -q 'weak.* P=4 T=1$' && \
   ! echo "$n2" | grep -q 'P=1 T=4$'; then
    ok "--nodes 2: P sempre múltiplo de 2; weak com MPI puro e 1 rank por nó"
else
    bad "--nodes 2: divisões P x T"
fi
odd="$(dry --nodes 2 --cores 3)"
if echo "$odd" | grep -q 'múltipla de 2'; then
    ok "--nodes 2 com --cores ímpar: erro de uso"
else
    bad "--nodes 2 com --cores ímpar: erro de uso"
fi
if dry --quick | grep -q '^perfil teste:' && [ "$(dry --suite gpu --gpu-seq-gens | grep -c '^\[gpu\] seq ')" -eq 0 ]; then
    ok "--quick = perfil teste; --gpu-seq-gens sem valores = sem sequencial"
else
    bad "--quick = perfil teste; --gpu-seq-gens sem valores = sem sequencial"
fi

echo
echo "Resultado: $pass ok, $fail falha(s)"
[ "$fail" -eq 0 ]
