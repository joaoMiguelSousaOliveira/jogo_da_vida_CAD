#!/usr/bin/env bash
# Testes do script de gráficos e tabelas (tools/plot_experiments.py).
#
# Uso:  tests/test_plots.sh          (PLOT_PY=python com matplotlib; padrão python3)
#
# Monta uma rodada sintética com tempos conhecidos (não precisa de nenhum binário) e confere:
#   [1] as dez figuras e o tabelas.md são gerados
#   [2] speedup, eficiência e eficiência fraca calculados certos (valores escolhidos à mão)
#   [3] execução com checksum_ok=0 fica fora das contas e é avisada no tabelas.md
#   [4] rodada só com CPU: figuras de GPU puladas com aviso, sem erro
#   [5] pasta sem raw.csv: erro de uso
#   [6] --antes (OpenMP-GPU antes × depois) e --cpu (CPU × GPU): figuras e contas
#   [7] --um-no (1 nó × 2 nós, base comum) e rodada com nodes = 2
#   [8] baseline anômalo (sequencial lenta e instável num N): faixa no gráfico e aviso
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PLOT_PY:-python3}"
PLOT="$ROOT/tools/plot_experiments.py"

if ! "$PY" -c 'import matplotlib' 2>/dev/null; then
    echo "matplotlib não encontrado em $PY (sudo apt install python3-matplotlib)" >&2
    exit 2
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

pass=0; fail=0
ok()  { pass=$((pass + 1)); printf '  ok    %s\n' "$1"; }
bad() { fail=$((fail + 1)); printf '  FALHA %s\n' "$1"; }

# Rodada sintética. Tempos de cálculo (ms), 3 medidas por configuração com mediana exata:
#   strong N=64: seq 1000; MPI 1x1 800; 2x1 500 (overlap 500, sendrecv 520); 1x2 400;
#                4x1 300 (sendrecv 310); 2x2 250 (sendrecv 260); 1x4 200
#   weak  64 colunas, 16 linhas/núcleo: seq 90; 1x1 100; 2x1 125; 1x2 110; 4x1 200; 1x4 160
#   gpu   N=64,128 com 10 e 100 gerações; seq só em 100 gerações
mkrun() {   # mkrun <pasta> <suites...>
    "$PY" - "$@" <<'PY'
import csv, json, sys
from pathlib import Path
d = Path(sys.argv[1]); suites = sys.argv[2:]; d.mkdir(parents=True)
cols = ["suite","version","halo","w","h","gens","gens_run","procs","threads","rep","read_ms",
        "h2d_ms","compute_ms","d2h_ms","write_ms","total_ms","comm_ms","mcups","checksum",
        "checksum_ref","checksum_ok"]
rows = []
def add(suite, version, w, h, gens, p, t, ms, halo="", h2d=0.0, d2h=0.0, comm="", ok=1):
    for rep, f in enumerate((0.98, 1.0, 1.02)):
        c = ms * f
        rows.append(dict(suite=suite, version=version, halo=halo, w=w, h=h, gens=gens,
            gens_run=gens, procs=p, threads=t, rep=rep, read_ms=1, h2d_ms=h2d, compute_ms=c,
            d2h_ms=d2h, write_ms=1, total_ms=c + h2d + d2h + 2,
            comm_ms=(comm * f if comm != "" else ""), mcups=w * h * gens / (c * 1e3),
            checksum="aa", checksum_ref="aa", checksum_ok=ok))
if "strong" in suites:
    add("strong", "seq", 64, 64, 10, 1, 1, 1000)
    for p, t, ms, sr in [(1,1,800,None),(2,1,500,520),(1,2,400,None),(4,1,300,310),
                         (2,2,250,260),(1,4,200,None)]:
        add("strong", "mpi_omp", 64, 64, 10, p, t, ms, halo="overlap", comm=10.0 * p)
        if sr:
            add("strong", "mpi_omp", 64, 64, 10, p, t, sr, halo="sendrecv", comm=20.0 * p)
    # execução inválida: se entrasse, a mediana do 4x1 mudaria
    rows.append(dict(rows[-1], procs=4, threads=1, halo="overlap", compute_ms=1, checksum="bb",
                     checksum_ok=0))
if "weak" in suites:
    add("weak", "seq", 64, 16, 10, 1, 1, 90)
    for p, t, ms in [(1,1,100),(2,1,125),(1,2,110),(4,1,200),(1,4,160)]:
        add("weak", "mpi_omp", 64, 16 * p * t, 10, p, t, ms, halo="overlap", comm=1.0)
if "gpu" in suites:
    for n in (64, 128):
        add("gpu", "seq", n, n, 100, 1, 1, 400 * n / 64)
        for g in (10, 100):
            for v, ms in [("cuda_basic", 10), ("cuda_tiled", 20), ("omp_gpu", 40)]:
                add("gpu", v, n, n, g, 1, 1, ms * g / 100 * n / 64, h2d=5, d2h=5)
with open(d / "raw.csv", "w", newline="") as f:
    w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
(d / "meta.json").write_text(json.dumps({"cpu": "CPU de teste", "physical_cores_allowed": 4,
    "gpu": "GPU de teste, 1.0", "commit": "0123456789abcdef", "dirty": False,
    "date": "2026-01-01T00:00:00", "args": {"runs": 3}}))
PY
}

echo "[1] Rodada completa"
mkrun "$TMP/full" strong weak gpu
if "$PY" "$PLOT" "$TMP/full" > "$TMP/full.log" 2>&1; then ok "termina com 0"; else cat "$TMP/full.log"; bad "termina com 0"; fi
missing=""
for f in strong_tempo strong_speedup strong_eficiencia strong_heatmap halo_comm weak_eficiencia \
         gpu_tempo gpu_mcups gpu_speedup gpu_transferencia; do
    [ -s "$TMP/full/figuras/$f.png" ] || missing="$missing $f"
done
if [ -z "$missing" ]; then ok "dez figuras PNG"; else bad "figuras ausentes:$missing"; fi
T="$TMP/full/figuras/tabelas.md"
if [ -s "$T" ] && grep -qi 'commit.*0123456789ab' "$T"; then ok "tabelas.md com a origem (commit)"; else bad "tabelas.md com a origem"; fi

echo "[2] Contas"
# linha: | P×T | halo | compute | desvio | speedup | eficiência | speedup sobre MPI 1×1 | comm |
row() { grep -F "$1" "$T" | head -1; }
check() {   # check <descrição> <trecho da linha> <valor esperado>
    if row "$2" | grep -qF "$3"; then ok "$1"; else bad "$1: esperado '$3' em: $(row "$2")"; fi
}
check "strong 2×1: speedup 2,00, eficiência 1,00, sobre MPI 1×1 1,60" "| 2×1 | overlap |" "| 2,00 | 1,00 | 1,60 |"
check "strong 2×2: speedup 4,00, eficiência 1,00" "| 2×2 | overlap |" "| 4,00 | 1,00 |"
check "strong 1×4: speedup 5,00, eficiência 1,25" "| 1×4 | overlap |" "| 5,00 | 1,25 |"
check "strong 4×1 sendrecv: speedup 3,23" "| 4×1 | sendrecv |" "| 3,23 |"
check "weak 4×1: eficiência fraca 0,50 (100/200)" "| 4×1 | 64×64 |" "| 0,50 |"
check "weak 1×4: eficiência fraca 0,62 (100/160)" "| 1×4 | 64×64 |" "| 0,62 |"
g100="$(sed -n '/^### GPU, 100 gerações/,/^###/p' "$T" | grep -F '| 128 | CUDA basic |')"
if echo "$g100" | grep -qF '| 40,00 | 26,67 |'; then
    ok "gpu 128, basic, 100 gerações: speedup 40,00 só cálculo, 26,67 com transferências"
else
    bad "gpu 128 basic 100 gerações: $g100"
fi
g10="$(sed -n '/^### GPU, 10 gerações/,/^###/p' "$T" | grep -F '| 128 | CUDA basic |')"
if echo "$g10" | grep -qF '| — | — |'; then
    ok "gpu sem sequencial nas mesmas gerações: speedup '—', não extrapolado"
else
    bad "gpu 10 gerações sem sequencial: $g10"
fi
check "halo 4×1: comm 40,0 (overlap) x 80,0 (sendrecv)" "| 4×1 | 40,0 |" "| 80,0 |"

echo "[3] Checksum inválido"
check "4×1 overlap: mediana sem a execução inválida (300,0)" "| 4×1 | overlap |" "| 300,0 |"
if grep -q '1 execução(ões) com checksum diferente' "$T"; then ok "avisado no tabelas.md"; else bad "avisado no tabelas.md"; fi

echo "[4] Rodada só de CPU"
mkrun "$TMP/cpu" strong weak
if "$PY" "$PLOT" "$TMP/cpu" > "$TMP/cpu.log" 2>&1 && grep -q 'suíte gpu ausente' "$TMP/cpu.log" \
   && [ ! -e "$TMP/cpu/figuras/gpu_tempo.png" ] && [ -s "$TMP/cpu/figuras/strong_speedup.png" ]; then
    ok "figuras de GPU puladas com aviso"
else
    cat "$TMP/cpu.log"; bad "figuras de GPU puladas com aviso"
fi

echo "[5] Pasta sem raw.csv"
mkdir "$TMP/vazia"
"$PY" "$PLOT" "$TMP/vazia" > "$TMP/v.log" 2>&1
rc=$?
if [ $rc -eq 2 ]; then ok "erro de uso"; else bad "erro de uso (código $rc)"; fi

echo "[6] Figuras que comparam rodadas (--antes, --cpu)"
# antes: o OpenMP-GPU 10x mais lento; o resto igual
mkrun "$TMP/antes" gpu
"$PY" - "$TMP/antes/raw.csv" <<'PY'
import csv, sys
p = sys.argv[1]; rows = list(csv.DictReader(open(p)))
for r in rows:
    if r["version"] == "omp_gpu":
        r["compute_ms"] = str(float(r["compute_ms"]) * 10)
w = csv.DictWriter(open(p, "w", newline=""), rows[0].keys()); w.writeheader(); w.writerows(rows)
PY
mkrun "$TMP/depois" gpu
if "$PY" "$PLOT" "$TMP/depois" --antes "$TMP/antes" --cpu "$TMP/full" > "$TMP/cmp.log" 2>&1 \
   && [ -s "$TMP/depois/figuras/gpu_omp_antes_depois.png" ] && [ -s "$TMP/depois/figuras/cpu_x_gpu.png" ]; then
    ok "gpu_omp_antes_depois e cpu_x_gpu gerados"
else
    cat "$TMP/cmp.log"; bad "gpu_omp_antes_depois e cpu_x_gpu gerados"
fi
T2="$TMP/depois/figuras/tabelas.md"
# 128, 100 gerações: seq 800; omp depois 80 (10,00), antes 800 (1,00); ganho 10x; basic 20 (40,00)
if grep -qF '| 128 | 100 | 1,00 | 10,00 | 10,0× | 40,00 |' "$T2"; then
    ok "antes × depois: speedups 1,00 → 10,00, ganho 10x, CUDA basic 40,00"
else
    bad "antes × depois: $(grep -F '| 128 | 100 |' "$T2" | head -1)"
fi
# CPU × GPU, N=64, 10 gerações: seq 1000 ms; maior P×T (4 núcleos) = 1×4 com 200 ms; basic 1 ms
if grep -F '| 64 | 10 | MPI + OpenMP' "$T2" | grep -qF '| 5,00 |' \
   && grep -F '| 64 | 10 | CUDA basic' "$T2" | grep -qF '| 1000,00 |'; then
    ok "CPU × GPU: MPI + OpenMP 4 núcleos 5,00; CUDA basic 1000,00 (sobre a sequencial da CPU)"
else
    bad "CPU × GPU: $(grep -F '| 64 | 10 |' "$T2" | tr '\n' ' ')"
fi
"$PY" "$PLOT" "$TMP/depois" --antes "$TMP/nao-existe" > "$TMP/ne.log" 2>&1
rc=$?
if [ $rc -eq 2 ]; then ok "--antes com pasta inexistente: erro de uso"; else bad "--antes inexistente (código $rc)"; fi

echo "[7] Dois nós (--um-no) e rodada com --nodes 2"
# rodada de 2 nós: só P par, sequencial num nó mais rápido (500 ms), 2x2 overlap em 125 ms
mkrun "$TMP/dois" strong weak
"$PY" - "$TMP/dois" <<'PY'
import csv, json, sys
d = sys.argv[1]; p = d + "/raw.csv"; rows = list(csv.DictReader(open(p)))
out = []
for r in rows:
    if r["version"] == "mpi_omp" and int(r["procs"]) % 2:
        continue
    if r["suite"] == "strong" and r["version"] == "seq":
        r["compute_ms"] = str(float(r["compute_ms"]) / 2)
    if (r["suite"], r["procs"], r["threads"], r["halo"]) == ("strong", "2", "2", "overlap"):
        r["compute_ms"] = str(float(r["compute_ms"]) / 2)
    out.append(r)
w = csv.DictWriter(open(p, "w", newline=""), rows[0].keys()); w.writeheader(); w.writerows(out)
m = json.load(open(d + "/meta.json")); m["nodes"] = 2; m["physical_cores_allowed"] = 8
json.dump(m, open(d + "/meta.json", "w"))
PY
if "$PY" "$PLOT" "$TMP/dois" --um-no "$TMP/full" > "$TMP/nos.log" 2>&1 \
   && [ -s "$TMP/dois/figuras/strong_nos.png" ]; then
    ok "strong_nos gerada"
else
    cat "$TMP/nos.log"; bad "strong_nos gerada"
fi
T3="$TMP/dois/figuras/tabelas.md"
# base comum = sequencial de 1 nó (1000 ms): 1 nó 1x4 200 ms (5,00); 2 nós 2x2 125 ms (8,00); 1,60
if grep -qF '| 4 | 1×4 overlap | 200,0 | 5,00 | 2×2 overlap | 125,0 | 8,00 | 1,60 |' "$T3"; then
    ok "strong_nos: speedup das duas sobre a sequencial de 1 nó; T(1 nó)/T(2 nós) = 1,60"
else
    bad "strong_nos: $(grep -F '| 4 |' "$T3" | tr '\n' ' ')"
fi
if grep -qF 'T(1) = sequencial' "$T3"; then
    ok "weak em 2 nós: sem 1x1, a base é a sequencial"
else
    bad "weak em 2 nós: base"
fi
"$PY" "$PLOT" "$TMP/full" --um-no "$TMP/full" > "$TMP/mesmo.log" 2>&1
if grep -q 'strong_nos pulada' "$TMP/mesmo.log" && [ ! -e "$TMP/full/figuras/strong_nos.png" ]; then
    ok "--um-no com o mesmo número de nós: aviso, sem figura"
else
    bad "--um-no com o mesmo número de nós"
fi

echo "[8] Baseline anômalo"
"$PY" - "$TMP/anom" <<'PY'
import csv, json, sys
from pathlib import Path
d = Path(sys.argv[1]); d.mkdir()
cols = ["suite","version","halo","w","h","gens","gens_run","procs","threads","rep","read_ms",
        "h2d_ms","compute_ms","d2h_ms","write_ms","total_ms","comm_ms","mcups","checksum",
        "checksum_ref","checksum_ok"]
rows = []
for n in (64, 128, 256, 512):
    for v, base in [("seq", 100.0), ("cuda_basic", 5.0)]:
        ms = base * (n / 64) ** 2
        # 256: sequencial 30% mais lenta e instável (desvio ~10%)
        f = (0.88, 1.0, 1.12) if (v, n) == ("seq", 256) else (0.99, 1.0, 1.01)
        if (v, n) == ("seq", 256):
            ms *= 1.43
        for rep, k in enumerate(f):
            c = ms * k
            rows.append(dict(suite="gpu", version=v, halo="", w=n, h=n, gens=100, gens_run=100,
                procs=1, threads=1, rep=rep, read_ms=1, h2d_ms=1, compute_ms=c, d2h_ms=1,
                write_ms=1, total_ms=c + 4, comm_ms="", mcups=n * n * 100 / (c * 1e3),
                checksum="aa", checksum_ref="aa", checksum_ok=1))
with open(d / "raw.csv", "w", newline="") as f:
    w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
(d / "meta.json").write_text(json.dumps({"cpu": "CPU", "commit": "0123456", "dirty": None}))
PY
"$PY" "$PLOT" "$TMP/anom" > "$TMP/anom.log" 2>&1
A="$TMP/anom/figuras/tabelas.md"
if grep -q 'Baseline anômalo em 256²' "$A" && [ "$(grep -c 'Baseline anômalo' "$A")" -eq 1 ]; then
    ok "só o N lento e instável (256²) é avisado"
else
    bad "aviso de baseline anômalo: $(grep 'anômalo' "$A")"
fi
if grep -q '(sem registro de mudanças não commitadas)' "$A"; then
    ok "dirty desconhecido continua registrado no tabelas.md"
else
    bad "dirty desconhecido no tabelas.md"
fi

echo
echo "Resultado: $pass ok, $fail falha(s)"
[ "$fail" -eq 0 ]
